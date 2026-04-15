"""High-performance binary parsers for Neuroshare-compatible files."""

from __future__ import annotations

import os
import struct
from collections import namedtuple
from datetime import datetime
from typing import Any, BinaryIO, Iterator, List, Optional, Sequence

import numpy as np

from .nsexceptions import NeuroshareError, NSReturnTypes

# ============================================================================
# File format constants
# ============================================================================

NEURALEV_FORMAT = "<8s2BH4I8H32s256sI"
NEUEVWAV_FORMAT = "<8sH2B2H2h2Bf6s"
NEUEVLBL_FORMAT = "<8sh16s6s"
NEUEVFLT_FORMAT = "<8sH2IHIIH2s"
DIGLABEL_FORMAT = "<8s16sB7s"
NSASEXEV_FORMAT = "<8s2BhBhBhBhBhBh6s"

NEURALEV_SIZE = struct.calcsize(NEURALEV_FORMAT)
NEV_EXT_HEADER_SIZE = struct.calcsize(NEUEVWAV_FORMAT)

NEURALCD_FORMAT = "<8s2BI16s256s2I8HI"
NEURALCD_SIZE = struct.calcsize(NEURALCD_FORMAT)
CC_FORMAT = "<2sH16s2B4h16s2IH2IH"
CC_SIZE = struct.calcsize(CC_FORMAT)

# ============================================================================
# Header and packet tuples
# ============================================================================

NEURALEV = namedtuple(
    "NEURALEV",
    (
        "header_type file_rev_major file_rev_minor file_flags bytes_headers "
        "bytes_data_packet timestamp_resolution sample_resolution time_origin "
        "application comment n_ext_headers"
    ),
)
NEUEVWAV = namedtuple(
    "NEUEVWAV",
    (
        "header_type packet_id phys_conn conn_pin dig_factor energy_thres "
        "high_thres low_thres number_sorted_units bytes_per_waveform "
        "stim_amp_dig_factor"
    ),
)
NEUEVLBL = namedtuple("NEUEVLBL", "header_type packet_id label")
NEUEVFLT = namedtuple(
    "NEUEVFLT",
    (
        "header_type packet_id high_freq_corner high_freq_order "
        "high_filter_type low_freq_corner low_freq_order low_filter_type"
    ),
)
DIGLABEL = namedtuple("DIGLABEL", "header_type label mode")

NEVEvent = namedtuple(
    "NEVEvent",
    (
        "timestamp packet_id reason reserved digital_input input1 input2 "
        "input3 input4 input5"
    ),
)
NEVSegment = namedtuple(
    "NEVSegment", "timestamp packet_id unit_class reserved waveform"
)

NEURALSG = namedtuple(
    "NEURALSG", "header_type label period channel_count channel_id"
)
NEURALCD = namedtuple(
    "NEURALCD",
    (
        "header_type maj_revision min_revision bytes_headers label comment "
        "period timestamp_resolution time_origin channel_count"
    ),
)
CC = namedtuple(
    "CC",
    (
        "header_type electrode_id electrode_label phys_conn conn_pin "
        "min_dig_value max_dig_value min_analog_value max_analog_value "
        "units high_freq_corner high_freq_order high_filter_type "
        "low_freq_corner low_freq_order low_filter_type"
    ),
)
Nsx22DataPacket = namedtuple(
    "Nsx22DataPacket", "timestamp n_data_points data_points"
)
NsxDataPacketSpec = namedtuple(
    "NsxDataPacketSpec", "timestamp n_data_points data_offset"
)


def _decode_text(value: bytes | str) -> str:
    """Decode null-terminated text stored in file headers."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    return value.split("\0", 1)[0]


def _proc_timestamp_struct(values: Sequence[int]) -> datetime:
    """Convert a Windows SYSTEMTIME tuple to Python datetime."""
    return datetime(
        values[0],
        values[1],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7] * 1000,
    )


def _validate_range(
    start_index: int, index_count: Optional[int], item_count: int
) -> tuple[int, int]:
    """Validate a requested sample range and normalize open-ended counts."""
    if start_index < 0:
        raise NeuroshareError(
            NSReturnTypes.NS_BADINDEX,
            f"invalid start index: {start_index}",
        )

    if index_count is None:
        index_count = item_count - start_index

    if index_count < 0:
        raise NeuroshareError(
            NSReturnTypes.NS_BADINDEX,
            f"invalid index count: {index_count}",
        )

    if start_index > item_count or start_index + index_count > item_count:
        raise NeuroshareError(
            NSReturnTypes.NS_BADINDEX,
            (
                f"requested slice [{start_index}, {start_index + index_count}) "
                f"outside 0..{item_count}"
            ),
        )

    return start_index, index_count


class NSParser:
    """Base parser class for Neuroshare-compatible binary files."""

    def __init__(self, fid: BinaryIO):
        self.fid = fid
        self.name = getattr(fid, "name", "")
        self.file_type = ""
        self.size = 0

    def close(self) -> None:
        if getattr(self, "fid", None) is None:
            return
        try:
            self.fid.close()
        except Exception:
            pass
        self.fid = None

    def __del__(self) -> None:
        self.close()

    def get_basic_header(self) -> Any:
        raise NotImplementedError

    def get_extended_headers(self) -> List[Any]:
        raise NotImplementedError


class NevParser(NSParser):
    """Parser for NEV event/spike files with vectorized packet access."""

    def __init__(self, fid: BinaryIO):
        super().__init__(fid)
        self.file_type = "NEURALEV"

        self.fid.seek(0, os.SEEK_END)
        self.size = self.fid.tell()
        self.fid.seek(0, os.SEEK_SET)

        self._basic_header = self._read_basic_header()
        header = self._basic_header
        self.n_ext_headers = header.n_ext_headers
        self.bytes_headers = header.bytes_headers
        self.bytes_data_packet = header.bytes_data_packet
        # The legacy pyns API uses sample_resolution as ticks-per-second.
        self.timestamp_resolution = header.sample_resolution
        self.sample_resolution = header.sample_resolution
        self.n_data_packets = 0
        self.sample_count = 0
        self.time_span = 0.0
        if self.bytes_data_packet > 0 and self.size >= self.bytes_headers:
            self.n_data_packets = (
                self.size - self.bytes_headers
            ) // self.bytes_data_packet
            self.sample_count = (self.bytes_data_packet - 8) // 2

        self._packet_dtype = np.dtype(
            [
                ("timestamp", "<u4"),
                ("packet_id", "<u2"),
                ("unit", "u1"),
                ("reserved", "u1"),
                ("waveform", ("<i2", self.sample_count)),
            ]
        )
        self._packet_array: Optional[np.ndarray] = None
        self._extended_headers: Optional[List[Any]] = None

        if self.n_data_packets:
            last_timestamp = int(self.get_packet_array()[-1]["timestamp"])
            self.time_span = float(last_timestamp) / self.timestamp_resolution

    def _read_basic_header(self) -> NEURALEV:
        self.fid.seek(0, os.SEEK_SET)
        try:
            values = struct.unpack(
                NEURALEV_FORMAT, self.fid.read(NEURALEV_SIZE)
            )
        except struct.error as exc:
            raise NeuroshareError(
                NSReturnTypes.NS_BADFILE,
                f"failed reading NEV header: {exc}",
            ) from exc

        header_type = _decode_text(values[0])
        if header_type != "NEURALEV":
            raise NeuroshareError(
                NSReturnTypes.NS_BADFILE,
                "cannot find NEURALEV header",
            )

        return NEURALEV(
            header_type=header_type,
            file_rev_major=values[1],
            file_rev_minor=values[2],
            file_flags=values[3],
            bytes_headers=values[4],
            bytes_data_packet=values[5],
            timestamp_resolution=values[6],
            sample_resolution=values[7],
            time_origin=_proc_timestamp_struct(values[8:16]),
            application=_decode_text(values[16]),
            comment=_decode_text(values[17]),
            n_ext_headers=values[18],
        )

    def get_basic_header(self) -> NEURALEV:
        return self._basic_header

    def get_extended_headers(self) -> List[Any]:
        if self._extended_headers is not None:
            return self._extended_headers

        headers: List[Any] = []
        self.fid.seek(NEURALEV_SIZE, os.SEEK_SET)
        for _ in range(self.n_ext_headers):
            raw_header = self.fid.read(NEV_EXT_HEADER_SIZE)
            if len(raw_header) != NEV_EXT_HEADER_SIZE:
                raise NeuroshareError(
                    NSReturnTypes.NS_BADFILE,
                    "failed reading NEV extended header",
                )

            header_type = _decode_text(raw_header[:8])
            if header_type == "NEUEVWAV":
                values = struct.unpack(NEUEVWAV_FORMAT, raw_header)
                headers.append(
                    NEUEVWAV(
                        header_type=_decode_text(values[0]),
                        packet_id=values[1],
                        phys_conn=values[2],
                        conn_pin=values[3],
                        dig_factor=values[4],
                        energy_thres=values[5],
                        high_thres=values[6],
                        low_thres=values[7],
                        number_sorted_units=values[8],
                        bytes_per_waveform=values[9],
                        stim_amp_dig_factor=values[10],
                    )
                )
            elif header_type == "NEUEVLBL":
                values = struct.unpack(NEUEVLBL_FORMAT, raw_header)
                headers.append(
                    NEUEVLBL(
                        header_type=_decode_text(values[0]),
                        packet_id=values[1],
                        label=_decode_text(values[2]),
                    )
                )
            elif header_type == "NEUEVFLT":
                values = struct.unpack(NEUEVFLT_FORMAT, raw_header)
                headers.append(
                    NEUEVFLT(
                        header_type=_decode_text(values[0]),
                        packet_id=values[1],
                        high_freq_corner=values[2],
                        high_freq_order=values[3],
                        high_filter_type=values[4],
                        low_freq_corner=values[5],
                        low_freq_order=values[6],
                        low_filter_type=values[7],
                    )
                )
            elif header_type == "DIGLABEL":
                values = struct.unpack(DIGLABEL_FORMAT, raw_header)
                headers.append(
                    DIGLABEL(
                        header_type=_decode_text(values[0]),
                        label=_decode_text(values[1]),
                        mode=values[2],
                    )
                )
            else:
                headers.append(None)

        self._extended_headers = headers
        return headers

    def get_extended_header(self, header_index: int) -> Any:
        headers = self.get_extended_headers()
        if header_index < 0 or header_index >= len(headers):
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid header index {header_index}",
            )
        return headers[header_index]

    def get_packet_array(self) -> np.ndarray:
        if self._packet_array is None:
            if self.n_data_packets == 0:
                self._packet_array = np.empty(0, dtype=self._packet_dtype)
            else:
                self._packet_array = np.memmap(
                    self.name,
                    dtype=self._packet_dtype,
                    mode="r",
                    offset=self.bytes_headers,
                    shape=(self.n_data_packets,),
                )
        return self._packet_array

    def get_packet_headers(self) -> Iterator[tuple[int, int, int]]:
        packets = self.get_packet_array()
        for packet in packets:
            yield (
                int(packet["timestamp"]),
                int(packet["packet_id"]),
                int(packet["unit"]),
            )

    def get_data_packets(self) -> Iterator[NEVEvent | NEVSegment]:
        for packet_index in range(self.n_data_packets):
            yield self.get_data_packet(packet_index)

    def get_data_packet(self, packet_index: int) -> NEVEvent | NEVSegment:
        if packet_index < 0 or packet_index >= self.n_data_packets:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid packet index {packet_index}",
            )

        packet = self.get_packet_array()[packet_index]
        timestamp = int(packet["timestamp"])
        packet_id = int(packet["packet_id"])
        unit = int(packet["unit"])
        reserved = int(packet["reserved"])
        waveform = packet["waveform"]

        if packet_id == 0:
            padded = np.zeros(6, dtype=np.int16)
            count = min(6, waveform.shape[0])
            padded[:count] = waveform[:count]
            return NEVEvent(
                timestamp=timestamp,
                packet_id=packet_id,
                reason=unit,
                reserved=reserved,
                digital_input=int(padded[0]),
                input1=int(padded[1]),
                input2=int(padded[2]),
                input3=int(padded[3]),
                input4=int(padded[4]),
                input5=int(padded[5]),
            )

        return NEVSegment(
            timestamp=timestamp,
            packet_id=packet_id,
            unit_class=unit,
            reserved=reserved,
            waveform=np.array(waveform, copy=True),
        )


class Nsx21Parser(NSParser):
    """Parser for NSx 2.1 files using memmap-backed channel access."""

    def __init__(self, fid: BinaryIO):
        super().__init__(fid)
        self.file_type = "NEURALSG"
        self.is_float = False
        self.bytes_per_point = 2

        self.fid.seek(24, os.SEEK_SET)
        period, channel_count = struct.unpack("<2I", self.fid.read(8))
        self.period = period
        self.channel_count = channel_count
        self.header_format = f"<8s16s2I{self.channel_count}I"
        self.header_size = struct.calcsize(self.header_format)

        self.fid.seek(0, os.SEEK_END)
        self.size = self.fid.tell()
        self.fid.seek(0, os.SEEK_SET)

        data_bytes = max(self.size - self.header_size, 0)
        self.n_data_points = data_bytes // (self.bytes_per_point * self.channel_count)
        self.timestamp_resolution = 30000.0
        self.time_span = (
            float(self.n_data_points * self.period) / self.timestamp_resolution
            if self.timestamp_resolution
            else 0.0
        )

        self._basic_header = self._read_basic_header()
        self._data_memmap: Optional[np.ndarray] = None

    def _read_basic_header(self) -> NEURALSG:
        self.fid.seek(0, os.SEEK_SET)
        try:
            values = struct.unpack(
                self.header_format, self.fid.read(self.header_size)
            )
        except struct.error as exc:
            raise NeuroshareError(
                NSReturnTypes.NS_BADFILE,
                f"failed reading NSx 2.1 header: {exc}",
            ) from exc

        return NEURALSG(
            header_type=_decode_text(values[0]),
            label=_decode_text(values[1]),
            period=values[2],
            channel_count=values[3],
            channel_id=np.array(values[4:], dtype=np.uint32),
        )

    def get_basic_header(self) -> NEURALSG:
        return self._basic_header

    def get_extended_headers(self) -> List[Any]:
        return []

    def _get_data_memmap(self) -> np.ndarray:
        if self._data_memmap is None:
            self._data_memmap = np.memmap(
                self.name,
                dtype="<i2",
                mode="r",
                offset=self.header_size,
                shape=(self.n_data_points, self.channel_count),
            )
        return self._data_memmap

    def get_analog_data(
        self,
        channel_index: int,
        start_index: int,
        index_count: Optional[int],
    ) -> np.ndarray:
        if channel_index < 0 or channel_index >= self.channel_count:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid channel index: {channel_index}",
            )

        start_index, index_count = _validate_range(
            start_index, index_count, self.n_data_points
        )
        stop_index = start_index + index_count
        return self._get_data_memmap()[start_index:stop_index, channel_index]

    def get_analog_data_block(
        self,
        start_index: int,
        index_count: Optional[int],
        channel_indexes: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        start_index, index_count = _validate_range(
            start_index, index_count, self.n_data_points
        )
        stop_index = start_index + index_count
        selection: slice | Sequence[int]
        selection = slice(None) if channel_indexes is None else channel_indexes
        return self._get_data_memmap()[start_index:stop_index, selection]


class Nsx22Parser(NSParser):
    """Parser for NSx 2.2/NS5 files with memmap-backed packet slicing."""

    def __init__(self, fid: BinaryIO):
        super().__init__(fid)

        self.fid.seek(0, os.SEEK_SET)
        header_type = struct.unpack("<8s", self.fid.read(8))[0]
        header_text = _decode_text(header_type)
        if header_text not in {"NEURALCD", "NEUCDFLT"}:
            raise NeuroshareError(
                NSReturnTypes.NS_BADFILE,
                f"cannot find NEURALCD header in {self.name}",
            )

        self.is_float = header_text == "NEUCDFLT"
        self.file_type = "NEUCDFLT" if self.is_float else "NEURALCD"
        self.bytes_per_point = 4 if self.is_float else 2
        self._sample_dtype = np.dtype("<f4" if self.is_float else "<i2")

        self.fid.seek(0, os.SEEK_END)
        self.size = self.fid.tell()
        self.fid.seek(0, os.SEEK_SET)

        self._basic_header = self._read_basic_header()
        self.channel_count = self._basic_header.channel_count
        self.bytes_headers = self._basic_header.bytes_headers
        self.timestamp_resolution = self._basic_header.timestamp_resolution
        self.period = self._basic_header.period
        self.sample_rate = (
            self.timestamp_resolution / self.period if self.period else 0.0
        )

        self._extended_headers: Optional[List[CC]] = None
        self._packet_specs: List[NsxDataPacketSpec] = []
        self._packet_memmaps: dict[int, np.ndarray] = {}
        self._scan_packets()

        counts = [packet.n_data_points for packet in self._packet_specs]
        self._packet_boundaries = np.concatenate(
            ([0], np.cumsum(np.asarray(counts, dtype=np.int64)))
        )
        self.n_data_points = int(self._packet_boundaries[-1])
        self.time_span = (
            float(self.n_data_points * self.period) / self.timestamp_resolution
            if self.timestamp_resolution
            else 0.0
        )

    def _read_basic_header(self) -> NEURALCD:
        self.fid.seek(0, os.SEEK_SET)
        try:
            values = struct.unpack(
                NEURALCD_FORMAT, self.fid.read(NEURALCD_SIZE)
            )
        except struct.error as exc:
            raise NeuroshareError(
                NSReturnTypes.NS_BADFILE,
                f"failed reading NSx 2.2 header: {exc}",
            ) from exc

        header_type = _decode_text(values[0])
        return NEURALCD(
            header_type=header_type,
            maj_revision=values[1],
            min_revision=values[2],
            bytes_headers=values[3],
            label=_decode_text(values[4]),
            comment=_decode_text(values[5]),
            period=values[6],
            timestamp_resolution=values[7],
            time_origin=_proc_timestamp_struct(values[8:16]),
            channel_count=values[16],
        )

    def _scan_packets(self) -> None:
        packet_payload_bytes = self.channel_count * self.bytes_per_point
        self.fid.seek(self.bytes_headers, os.SEEK_SET)

        while True:
            packet_header = self.fid.read(9)
            if len(packet_header) == 0:
                break
            if len(packet_header) != 9:
                raise NeuroshareError(
                    NSReturnTypes.NS_BADFILE,
                    "truncated NSx data packet header",
                )

            marker, timestamp, n_data_points = struct.unpack(
                "<B2I", packet_header
            )
            if marker != 1:
                raise NeuroshareError(
                    NSReturnTypes.NS_BADFILE,
                    f"invalid NSx data packet marker: {marker}",
                )

            data_offset = self.fid.tell()
            expected_bytes = n_data_points * packet_payload_bytes
            if data_offset + expected_bytes > self.size:
                raise NeuroshareError(
                    NSReturnTypes.NS_BADFILE,
                    "truncated NSx data packet payload",
                )

            self._packet_specs.append(
                NsxDataPacketSpec(
                    timestamp=timestamp,
                    n_data_points=n_data_points,
                    data_offset=data_offset,
                )
            )
            self.fid.seek(expected_bytes, os.SEEK_CUR)

    def get_basic_header(self) -> NEURALCD:
        return self._basic_header

    def get_extended_headers(self) -> List[CC]:
        if self._extended_headers is not None:
            return self._extended_headers

        headers: List[CC] = []
        self.fid.seek(NEURALCD_SIZE, os.SEEK_SET)
        for _ in range(self.channel_count):
            raw_header = self.fid.read(CC_SIZE)
            if len(raw_header) != CC_SIZE:
                raise NeuroshareError(
                    NSReturnTypes.NS_BADFILE,
                    "failed reading NSx extended header",
                )
            values = struct.unpack(CC_FORMAT, raw_header)
            headers.append(
                CC(
                    header_type=_decode_text(values[0]),
                    electrode_id=values[1],
                    electrode_label=_decode_text(values[2]),
                    phys_conn=values[3],
                    conn_pin=values[4],
                    min_dig_value=values[5],
                    max_dig_value=values[6],
                    min_analog_value=values[7],
                    max_analog_value=values[8],
                    units=_decode_text(values[9]),
                    high_freq_corner=values[10],
                    high_freq_order=values[11],
                    high_filter_type=values[12],
                    low_freq_corner=values[13],
                    low_freq_order=values[14],
                    low_filter_type=values[15],
                )
            )

        self._extended_headers = headers
        return headers

    def get_extended_header(self, header_index: int) -> CC:
        headers = self.get_extended_headers()
        if header_index < 0 or header_index >= len(headers):
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid header index: {header_index}",
            )
        return headers[header_index]

    def _get_packet_memmap(self, packet_index: int) -> np.ndarray:
        if packet_index not in self._packet_memmaps:
            packet = self._packet_specs[packet_index]
            self._packet_memmaps[packet_index] = np.memmap(
                self.name,
                dtype=self._sample_dtype,
                mode="r",
                offset=packet.data_offset,
                shape=(packet.n_data_points, self.channel_count),
            )
        return self._packet_memmaps[packet_index]

    def _locate_packet_index(self, global_index: int) -> int:
        if global_index < 0 or global_index >= self.n_data_points:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid sample index: {global_index}",
            )
        return int(
            np.searchsorted(
                self._packet_boundaries, global_index, side="right"
            )
            - 1
        )

    def get_analog_data(
        self,
        channel_index: int,
        start_index: int,
        index_count: Optional[int],
    ) -> np.ndarray:
        if channel_index < 0 or channel_index >= self.channel_count:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid channel index: {channel_index}",
            )

        start_index, index_count = _validate_range(
            start_index, index_count, self.n_data_points
        )
        if index_count == 0:
            return np.empty(0, dtype=self._sample_dtype)

        stop_index = start_index + index_count
        first_packet = self._locate_packet_index(start_index)
        first_packet_stop = int(self._packet_boundaries[first_packet + 1])
        if stop_index <= first_packet_stop:
            packet_start = int(self._packet_boundaries[first_packet])
            local_start = start_index - packet_start
            local_stop = local_start + index_count
            return self._get_packet_memmap(first_packet)[
                local_start:local_stop, channel_index
            ]

        out = np.empty(index_count, dtype=self._sample_dtype)
        cursor = 0
        for packet_index in range(first_packet, len(self._packet_specs)):
            packet_start = int(self._packet_boundaries[packet_index])
            packet_stop = int(self._packet_boundaries[packet_index + 1])
            if packet_start >= stop_index:
                break

            local_start = max(start_index - packet_start, 0)
            local_stop = min(stop_index - packet_start, packet_stop - packet_start)
            if local_stop <= local_start:
                continue

            chunk = self._get_packet_memmap(packet_index)[
                local_start:local_stop, channel_index
            ]
            next_cursor = cursor + chunk.shape[0]
            out[cursor:next_cursor] = chunk
            cursor = next_cursor

        return out

    def get_analog_data_block(
        self,
        start_index: int,
        index_count: Optional[int],
        channel_indexes: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        start_index, index_count = _validate_range(
            start_index, index_count, self.n_data_points
        )
        if index_count == 0:
            if channel_indexes is None:
                return np.empty((0, self.channel_count), dtype=self._sample_dtype)
            return np.empty((0, len(channel_indexes)), dtype=self._sample_dtype)

        selection: slice | Sequence[int]
        selection = slice(None) if channel_indexes is None else channel_indexes

        stop_index = start_index + index_count
        first_packet = self._locate_packet_index(start_index)
        first_packet_stop = int(self._packet_boundaries[first_packet + 1])
        if stop_index <= first_packet_stop:
            packet_start = int(self._packet_boundaries[first_packet])
            local_start = start_index - packet_start
            local_stop = local_start + index_count
            return self._get_packet_memmap(first_packet)[
                local_start:local_stop, selection
            ]

        first_chunk: Optional[np.ndarray] = None
        out: Optional[np.ndarray] = None
        cursor = 0
        for packet_index in range(first_packet, len(self._packet_specs)):
            packet_start = int(self._packet_boundaries[packet_index])
            packet_stop = int(self._packet_boundaries[packet_index + 1])
            if packet_start >= stop_index:
                break

            local_start = max(start_index - packet_start, 0)
            local_stop = min(stop_index - packet_start, packet_stop - packet_start)
            if local_stop <= local_start:
                continue

            chunk = self._get_packet_memmap(packet_index)[
                local_start:local_stop, selection
            ]
            if first_chunk is None:
                first_chunk = chunk
                out_shape = (index_count,) if chunk.ndim == 1 else (
                    index_count,
                    chunk.shape[1],
                )
                out = np.empty(out_shape, dtype=self._sample_dtype)

            next_cursor = cursor + chunk.shape[0]
            out[cursor:next_cursor] = chunk
            cursor = next_cursor

        if out is None:
            return np.empty((0, self.channel_count), dtype=self._sample_dtype)
        return out

    def get_data_packet(self, packet_index: int) -> Nsx22DataPacket:
        if packet_index < 0 or packet_index >= len(self._packet_specs):
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid packet index: {packet_index}",
            )
        packet = self._packet_specs[packet_index]
        return Nsx22DataPacket(
            timestamp=packet.timestamp,
            n_data_points=packet.n_data_points,
            data_points=self._get_packet_memmap(packet_index),
        )


def ParserFactory(filename: str) -> NSParser:
    """Return the parser matching the file signature."""
    if not os.path.exists(filename):
        raise NeuroshareError(
            NSReturnTypes.NS_BADFILE, f"file not found: {filename}"
        )

    try:
        fid = open(filename, "rb")
    except OSError as exc:
        raise NeuroshareError(
            NSReturnTypes.NS_BADFILE,
            f"failed to open {filename}: {exc}",
        ) from exc

    try:
        magic = fid.read(8)
        fid.seek(0, os.SEEK_SET)
        if magic == b"NEURALEV":
            return NevParser(fid)
        if magic == b"NEURALSG":
            return Nsx21Parser(fid)
        if magic in (b"NEURALCD", b"NEUCDFLT"):
            return Nsx22Parser(fid)
    except Exception:
        fid.close()
        raise

    fid.close()
    raise NeuroshareError(
        NSReturnTypes.NS_BADFILE,
        f"invalid or corrupt file: {filename}",
    )
