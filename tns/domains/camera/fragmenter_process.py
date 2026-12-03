"""Segment fragmenter, executed in the child process of the fragmenter worker.

Deliberately depends on nothing that reaches back into the running TNS instance,
so that the child process can be created with the forkserver start method to reduce
memory usage.
"""

from __future__ import annotations

import datetime
import errno
import logging
import os
import re
import shutil
import subprocess as sp
from typing import TYPE_CHECKING

import psutil
from path import Path

from tns.domains.camera.const import MP4BOX_PATH
from tns.helpers import get_utc_offset
from tns.helpers.child_process_worker import ChildProcessWork
from tns.helpers.logs import LogPipe
from tns.helpers.platform import find_ffmpeg_binary, find_mp4box_binary

if TYPE_CHECKING:
    from multiprocessing.synchronize import Event

TIMELAPSE_FFMPEG_TIMEOUT = 10
_STRFTIME_SEGMENT_STEM_LENGTH = 14


def _get_open_files(path: str, process: psutil.Process) -> list[str]:
    """Get open files for a process."""
    files = []
    norm_dir = os.path.normcase(os.path.normpath(path))
    prefix = norm_dir if norm_dir.endswith(os.sep) else norm_dir + os.sep
    try:
        open_files = process.open_files()
        for file in open_files:
            norm_file = os.path.normcase(os.path.normpath(file.path))
            if norm_file.startswith(prefix):
                files.append(os.path.basename(file.path))
    except psutil.Error:
        pass
    return files


def _get_mp4_files_to_fragment(path: str) -> list[str]:
    """Get mp4 files that are not in use by ffmpeg/gstreamer."""
    mp4_files = [
        file for file in Path(path).walkfiles() if file.endswith((".mp4", ".m4s"))
    ]
    files_in_use = ["init.mp4"]
    for process in psutil.process_iter():
        try:
            process_name = process.name().lower()
            if any(pattern in process_name for pattern in ("ffmpeg", "gstreamer")):
                files_in_use.extend(_get_open_files(path, process))
        except psutil.Error:
            pass
    return [str(f.name) for f in mp4_files if str(f.name) not in files_in_use]


def _extract_extinf_number(playlist_content: str, file: str) -> float | None:
    """Extract the EXTINF number from a HLS playlist."""
    # Escape special regex characters in the file name
    escaped_file = re.escape(file)

    # Simplified pattern
    pattern = rf"#EXTINF:(\d+(?:\.\d+)?)[^\n]*\n(?:(?!#EXTINF)[^\n]*\n)*{escaped_file}"

    match = re.search(pattern, playlist_content)

    if match:
        # Extract the duration number from the match
        return float(match.group(1))
    return None


def _extract_program_date_time(
    playlist_content: str, file: str
) -> datetime.datetime | None:
    """Extract the EXT-X-PROGRAM-DATE-TIME timestamp from an HLS playlist."""
    escaped_file = re.escape(file)
    pattern = (
        r"#EXT-X-PROGRAM-DATE-TIME:"
        rf"([^\n]+)\n(?:(?!#EXT-X-PROGRAM-DATE-TIME)[^\n]*\n)*{escaped_file}"
    )

    match = re.search(pattern, playlist_content)

    try:
        if match:
            raw_ts = match.group(1).strip()
            # Python <3.11 fromisoformat does not accept 'Z' or '+HHMM' without ':'
            normalized_ts = re.sub(r"Z$", "+00:00", raw_ts)
            normalized_ts = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", normalized_ts)
            parsed = datetime.datetime.fromisoformat(normalized_ts)
            if parsed.tzinfo is not None:
                return parsed.astimezone(datetime.timezone.utc)
            return (parsed - get_utc_offset()).replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        pass
    return None


def _get_orig_ctime(
    file: str, program_date_time: datetime.datetime | None
) -> datetime.datetime:
    """Return the creation time of a segment from metadata or filename stem."""
    if program_date_time:
        return program_date_time
    stem = file.split(".", maxsplit=1)[0]
    if len(stem) == _STRFTIME_SEGMENT_STEM_LENGTH and stem.isdigit():
        return datetime.datetime.strptime(stem, "%Y%m%d%H%M%S").replace(
            tzinfo=datetime.timezone.utc
        )
    return datetime.datetime.fromtimestamp(int(stem), tz=datetime.timezone.utc)


def _read_segment_payload(init_path: str, segment_path: str) -> bytes:
    """Read and concatenate init and segment bytes for FFmpeg stdin piping."""
    with open(init_path, "rb") as init_file:
        init_bytes = init_file.read()
    with open(segment_path, "rb") as segment_file:
        segment_bytes = segment_file.read()
    return init_bytes + segment_bytes


def fragmenter_logger_names(camera_identifier: str) -> tuple[str, str]:
    """Return the names of the loggers the fragmenter child process creates.

    Named after the fragmenter module so that log levels configured for it also apply
    to the child process.
    """
    logger_name = "tns.domains.camera.fragmenter"
    return (
        f"{logger_name}.subprocess.{camera_identifier}",
        f"{logger_name}.{camera_identifier}.mp4box",
    )


class FragmenterWork(ChildProcessWork):
    """Fragment the segments of a camera inside the child process."""

    def __init__(
        self,
        camera_identifier: str,
        temp_segments_folder: str,
        segments_folder: str,
        timelapse_folder: str | None,
        temp_timelapse_folder: str | None,
        worker_event: Event,
    ) -> None:
        self._camera_identifier = camera_identifier
        self.temp_segments_folder = temp_segments_folder
        self.segments_folder = segments_folder
        self._timelapse_folder = timelapse_folder
        self._temp_timelapse_folder = temp_timelapse_folder
        self._worker_event = worker_event
        self._logger = logging.getLogger(fragmenter_logger_names(camera_identifier)[0])
        self._log_pipe: LogPipe

    @property
    def logger_names(self) -> tuple[str, ...]:
        """Return the names of the loggers the work uses in the child process."""
        return fragmenter_logger_names(self._camera_identifier)

    def initialize(self) -> None:
        """Create the MP4Box log pipe, which can't be pickled."""
        self._log_pipe = LogPipe(
            logging.getLogger(fragmenter_logger_names(self._camera_identifier)[1]),
            logging.DEBUG,
        )

    def work_input(self, item) -> dict | None:
        """Handle input commands in the child process."""
        cmd = item.get("cmd")
        if cmd not in ("fragment", "drain"):
            return None

        self._logger.debug(
            f"Checking for new segments to fragment in {self.temp_segments_folder}"
        )
        mp4s = sorted(_get_mp4_files_to_fragment(self.temp_segments_folder))
        if cmd == "fragment":
            mp4s = mp4s[:5]
        for mp4 in mp4s:
            self._logger.debug(f"Processing {mp4}")
            if mp4.split(".")[1] == "m4s":
                self._handle_m4s(mp4)
            else:
                self._handle_mp4(mp4)

        if cmd == "drain":
            return {"drained": True}
        return None

    def _mp4box_command(self, file: str) -> bool:
        """Create fragmented fmp4 from mp4 using MP4Box."""
        outdir = os.path.join(self.temp_segments_folder, file.split(".", maxsplit=1)[0])
        os.makedirs(outdir, exist_ok=True)
        mp4box_bin = find_mp4box_binary() or MP4BOX_PATH
        try:
            sp.run(  # type: ignore[call-overload]
                [
                    mp4box_bin,
                    "-logs",
                    "dash@error:ncl",
                    "-noprog",
                    "-dash",
                    "10000",
                    "-rap",
                    "-frag-rap",
                    "-segment-name",
                    "clip_",
                    "-out",
                    os.path.join(outdir, "master.m3u8"),
                    os.path.join(self.temp_segments_folder, file),
                ],
                stdout=self._log_pipe,
                stderr=self._log_pipe,
                check=True,
            )
        except sp.CalledProcessError as err:
            self._logger.error("MP4Box command failed", exc_info=err)
            return False
        return True

    def _segment_hook_mp4box(self, file: str, orig_ctime: datetime.datetime) -> None:
        """Perform per fragment tasks before moving fragment to storage.

        Currently only used for extracting timelapse frames from fragments.
        """
        if self._timelapse_folder is None or self._temp_timelapse_folder is None:
            return

        frame_filename = os.path.splitext(os.path.basename(file))[0] + ".jpg"
        tmp_frame_path = os.path.join(self._temp_timelapse_folder, frame_filename)
        frame_path = os.path.join(self._timelapse_folder, frame_filename)
        init_path = os.path.join(
            self.temp_segments_folder, file.split(".", maxsplit=1)[0], "clip_init.mp4"
        )
        segment_path = os.path.join(
            self.temp_segments_folder, file.split(".", maxsplit=1)[0], "clip_1.m4s"
        )

        self._extract_timelapse_frame(
            init_path, segment_path, tmp_frame_path, frame_path, orig_ctime
        )

    def _segment_hook(self, file: str, orig_ctime: datetime.datetime) -> None:
        """Perform per fragment tasks before moving fragment to storage.

        Currently only used for extracting timelapse frames from fragments.
        """
        if self._timelapse_folder is None or self._temp_timelapse_folder is None:
            return

        frame_filename = os.path.splitext(os.path.basename(file))[0] + ".jpg"
        tmp_frame_path = os.path.join(self._temp_timelapse_folder, frame_filename)
        frame_path = os.path.join(self._timelapse_folder, frame_filename)
        init_path = os.path.join(self.temp_segments_folder, "init.mp4")
        segment_path = os.path.join(self.temp_segments_folder, file)

        self._extract_timelapse_frame(
            init_path, segment_path, tmp_frame_path, frame_path, orig_ctime
        )

    def _extract_timelapse_frame(
        self,
        init_path: str,
        segment_path: str,
        tmp_frame_path: str,
        frame_path: str,
        orig_ctime: datetime.datetime,
    ) -> None:
        """Extract a timelapse frame from segment files."""
        try:
            ffmpeg_bin = find_ffmpeg_binary() or "ffmpeg"
            payload = _read_segment_payload(init_path, segment_path)
            cmd = [
                ffmpeg_bin,
                "-skip_frame",
                "nokey",
                "-i",
                "pipe:0",
                "-frames:v",
                "1",
                "-update",
                "true",
                "-f",
                "mjpeg",
                tmp_frame_path,
                "-y",
            ]

            result = sp.run(
                cmd,
                input=payload,
                capture_output=True,
                timeout=TIMELAPSE_FFMPEG_TIMEOUT,
                check=False,
            )
            if result.returncode == 0:
                self._logger.debug(f"Timelapse: Extracted frame {tmp_frame_path}")
                self._send_files_metadata(frame_path, orig_ctime, None)
                shutil.move(tmp_frame_path, frame_path)
            else:
                stderr_text = (
                    result.stderr.decode(errors="replace")
                    if isinstance(result.stderr, bytes)
                    else result.stderr
                )
                self._logger.warning(
                    f"Timelapse: Failed to extract frame {frame_path}: {stderr_text}"
                )
                os.remove(tmp_frame_path)

        except FileNotFoundError as error:
            self._logger.debug(f"Timelapse file not found: {error}")

        except (OSError, sp.TimeoutExpired, sp.SubprocessError) as error:
            self._logger.error(
                f"Timelapse: Error extracting frame {frame_path}: {error}"
            )

        finally:
            try:
                os.remove(tmp_frame_path)
            except FileNotFoundError:
                pass

    def _move_to_segments_folder_mp4box(
        self, file: str, orig_ctime: datetime.datetime
    ) -> None:
        """Move fragmented mp4 created by mp4box to segments folder."""
        self._segment_hook_mp4box(file, orig_ctime)
        try:
            shutil.move(
                os.path.join(
                    self.temp_segments_folder,
                    file.split(".", maxsplit=1)[0],
                    "clip_1.m4s",
                ),
                os.path.join(
                    self.segments_folder, file.split(".", maxsplit=1)[0] + ".m4s"
                ),
            )
            shutil.move(
                os.path.join(
                    self.temp_segments_folder,
                    file.split(".", maxsplit=1)[0],
                    "clip_init.mp4",
                ),
                os.path.join(self.segments_folder, "init.mp4"),
            )
        except FileNotFoundError:
            self._logger.debug(f"{file} not found")

    def _move_to_segments_folder(
        self, file: str, orig_ctime: datetime.datetime
    ) -> None:
        """Move fragmented mp4 created by encoder to segments folder."""
        self._segment_hook(file, orig_ctime)
        try:
            shutil.move(
                os.path.join(self.temp_segments_folder, file),
                os.path.join(self.segments_folder, file),
            )
            shutil.copy(
                os.path.join(self.temp_segments_folder, "init.mp4"),
                os.path.join(self.segments_folder, "init.mp4"),
            )
        except FileNotFoundError:
            self._logger.debug(f"{file} not found", exc_info=True)
        except OSError as err:
            if err.errno == errno.ENOSPC:
                self._logger.error(
                    "No space left on device, trigger tier check",
                    exc_info=err,
                )
                self._worker_event.clear()
                self.output_queue.put(
                    {
                        "error": "no_space_left",
                    }
                )
                self._worker_event.wait(timeout=1)

    def _send_files_metadata(
        self, path: str, orig_ctime: datetime.datetime, duration: float | None
    ) -> None:
        """Save temporary metadata which is later used when inserting into the DB."""
        self._worker_event.clear()
        self.output_queue.put(
            {
                "path": path,
                "orig_ctime": orig_ctime,
                "duration": duration,
            }
        )
        self._worker_event.wait(timeout=1)

    def _read_m3u8_mp4box(self, file: str) -> str:
        """Read m3u8 file created by MP4Box."""
        return open(
            os.path.join(
                self.temp_segments_folder,
                file.split(".", maxsplit=1)[0],
                "master_1.m3u8",
            ),
            encoding="utf-8",
        ).read()

    def _read_m3u8(self) -> str:
        """Read m3u8 file created by encoder."""
        return open(
            os.path.join(
                self.temp_segments_folder,
                "index.m3u8",
            ),
            encoding="utf-8",
        ).read()

    def _handle_mp4(self, file: str) -> None:
        """Handle mp4 files."""
        try:
            if self._mp4box_command(file):
                extinf = _extract_extinf_number(
                    self._read_m3u8_mp4box(file), "clip_1.m4s"
                )
                if extinf:
                    orig_ctime = _get_orig_ctime(file, None)
                    self._send_files_metadata(
                        os.path.join(
                            self.segments_folder,
                            file.split(".", maxsplit=1)[0] + ".m4s",
                        ),
                        orig_ctime,
                        extinf,
                    )
                    self._move_to_segments_folder_mp4box(file, orig_ctime)
                else:
                    self._logger.error(f"Failed to get extinf for {file}")
        except Exception as err:  # pylint: disable=broad-except
            self._logger.error(f"Failed to fragment {file}", exc_info=err)

        try:
            os.remove(os.path.join(self.temp_segments_folder, file))
            shutil.rmtree(
                os.path.join(self.temp_segments_folder, file.split(".", maxsplit=1)[0]),
            )
        except FileNotFoundError as err:
            self._logger.error("Failed to delete broken fragment", exc_info=err)

    def _handle_m4s(self, file: str) -> None:
        """Handle m4s (fragmented mp4) files."""
        try:
            m3u8 = self._read_m3u8()
            extinf = _extract_extinf_number(m3u8, file)
            program_date_time = _extract_program_date_time(m3u8, file)
            if extinf:
                orig_ctime = _get_orig_ctime(file, program_date_time)
                self._send_files_metadata(
                    os.path.join(self.segments_folder, file), orig_ctime, extinf
                )
                self._move_to_segments_folder(file, orig_ctime)
            else:
                self._logger.error(f"Failed to get extinf for {file}")
                os.remove(os.path.join(self.temp_segments_folder, file))
        except Exception as err:  # pylint: disable=broad-except
            self._logger.error(f"Failed to process m4s file {file}", exc_info=err)
        finally:
            try:
                os.remove(os.path.join(self.temp_segments_folder, file))
            except FileNotFoundError:
                pass
