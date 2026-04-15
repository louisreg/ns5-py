"""Entity classes for Neuroshare-style analog, event, and spike data."""

from __future__ import annotations

from collections import namedtuple
from typing import TYPE_CHECKING, Final, Optional

import numpy as np

from .nsexceptions import NeuroshareError, NSReturnTypes

if TYPE_CHECKING:
    from .nsparser import (
        CC,
        NEUEVFLT,
        NEUEVLBL,
        NEUEVWAV,
        NevParser,
        Nsx21Parser,
        Nsx22Parser,
    )

    AnalogParser = Nsx21Parser | Nsx22Parser
    SegmentHeaderMap = dict[str, NEUEVWAV | NEUEVFLT | NEUEVLBL]

EntityInfo = namedtuple("EntityInfo", "label entity_type item_count")
EventInfo = namedtuple(
    "EventInfo", "event_type min_data_length max_data_length csv_desc"
)
SegmentInfo = namedtuple(
    "SegmentInfo",
    "source_count min_sample_count max_sample_count sample_rate units",
)
SegSourceInfo = namedtuple(
    "SegSourceInfo",
    (
        "min_val max_val resolution subsample_shift location_x location_y "
        "location_z location_user high_freq_corner high_freq_order "
        "high_filter_type low_freq_corner low_freq_order low_filter_type "
        "probe_info"
    ),
)
AnalogInfo = namedtuple(
    "AnalogInfo",
    (
        "sample_rate min_val max_val units resolution location_x location_y "
        "location_z location_user high_freq_corner high_freq_order "
        "high_filter_type low_freq_corner low_freq_order low_filter_type "
        "probe_info"
    ),
)
NeuralInfo = namedtuple(
    "NeuralInfo", "source_entity_id source_unit_id probe_info"
)


class EntityType:
    """Entity type constants with pyns-compatible aliases."""

    UNKNOWN: Final = 0
    EVENT: Final = 1
    ANALOG: Final = 2
    SEGMENT: Final = 3
    NEURAL: Final = 4

    unknown: Final = UNKNOWN
    event: Final = EVENT
    analog: Final = ANALOG
    segment: Final = SEGMENT
    neural: Final = NEURAL

    _TYPE_STRINGS = {
        UNKNOWN: "unknown",
        EVENT: "event",
        ANALOG: "analog",
        SEGMENT: "segment",
        NEURAL: "neural",
    }

    @classmethod
    def get_entity_string(cls, entity_type: int) -> str:
        return cls._TYPE_STRINGS.get(entity_type, "unknown")

    @classmethod
    def get_entity_id(cls, entity_string: str) -> int:
        entity_string = entity_string.lower()
        for entity_id, name in cls._TYPE_STRINGS.items():
            if name == entity_string:
                return entity_id
        raise NeuroshareError(
            NSReturnTypes.NS_TYPEERROR,
            f"invalid entity string: {entity_string}",
        )


class EventType:
    """Digital event type constants."""

    TEXT: Final = 1
    CSV: Final = 2
    BYTE: Final = 3
    WORD: Final = 4
    DWORD: Final = 5

    text: Final = TEXT
    csv: Final = CSV
    byte: Final = BYTE
    word: Final = WORD
    dword: Final = DWORD


def _ensure_items(entity: "Entity") -> None:
    if entity.item_count == 0:
        raise NeuroshareError(
            NSReturnTypes.NS_NODATA,
            f"entity has no data: {entity.label}",
        )


def _search_packet_time(
    packet_data: np.ndarray,
    item_count: int,
    resolution: float,
    time: float,
    flag: int,
) -> int:
    """Shared search routine for event and spike timestamps."""
    if flag not in (-1, 0, 1):
        raise NeuroshareError(
            NSReturnTypes.NS_BADINDEX,
            f"invalid flag value {flag}",
        )
    if item_count == 0:
        raise NeuroshareError(NSReturnTypes.NS_NODATA, "entity has no data")

    timestamps = packet_data[:item_count, 0].astype(np.float64) / resolution
    if time < timestamps[0] and flag == -1:
        raise NeuroshareError(
            NSReturnTypes.NS_BADINDEX,
            f"before first entry: {time}",
        )
    if time > timestamps[-1] and flag == 1:
        raise NeuroshareError(
            NSReturnTypes.NS_BADINDEX,
            f"after last entry: {time}",
        )

    index = int(np.searchsorted(timestamps, time, side="left"))
    if index == 0:
        return 0
    if index >= item_count:
        return item_count - 1
    if flag == -1:
        return index - 1
    if flag == 1:
        return index

    left_delta = abs(timestamps[index - 1] - time)
    right_delta = abs(timestamps[index] - time)
    return index if right_delta < left_delta else index - 1


class Entity:
    """Base class shared by all Neuroshare entities."""

    PACKET_DATA_ALLOC = 10 * 1024

    def __init__(
        self,
        parser: NevParser | AnalogParser,
        electrode_id: int,
    ) -> None:
        self.parser: NevParser | AnalogParser = parser
        self.electrode_id: int = electrode_id
        self.item_count: int = 0
        self.packet_data: np.ndarray = np.empty((0, 2), dtype=np.uint32)
        self.entity_type: int = EntityType.UNKNOWN
        self._label: str = ""

    @property
    def label(self) -> str:
        return self._label

    @label.setter
    def label(self, value: str) -> None:
        self._label = value

    def get_entity_info(self) -> EntityInfo:
        return EntityInfo(self.label, self.entity_type, self.item_count)

    def add_packet_data(self, timestamp: int, packet_index: int) -> None:
        if self.item_count >= self.packet_data.shape[0]:
            new_size = self.packet_data.shape[0] + self.PACKET_DATA_ALLOC
            self.packet_data = np.resize(self.packet_data, (new_size, 2))
        self.packet_data[self.item_count, 0] = timestamp
        self.packet_data[self.item_count, 1] = packet_index
        self.item_count += 1

    def resize_packet_data(self) -> None:
        self.packet_data = np.resize(self.packet_data, (self.item_count, 2))


class SegmentEntity(Entity):
    """Spike/segment entity backed by NEV packets."""

    def __init__(self, parser: NevParser, electrode_id: int) -> None:
        super().__init__(parser, electrode_id)
        self.entity_type = EntityType.SEGMENT
        self.parser: NevParser
        self._extended_header_cache: Optional[SegmentHeaderMap] = None

    @property
    def label(self) -> str:
        return self._label or f"elec{self.electrode_id}"

    @label.setter
    def label(self, value: str) -> None:
        self._label = value

    def get_segment_info(self) -> SegmentInfo:
        units = "uV"
        if 5120 < self.electrode_id < 10240:
            units = "V"
        return SegmentInfo(
            1,
            self.parser.sample_count,
            self.parser.sample_count,
            self.parser.timestamp_resolution,
            units,
        )

    def get_extended_headers(self) -> SegmentHeaderMap:
        if self._extended_header_cache is None:
            headers: SegmentHeaderMap = {}
            for header in self.parser.get_extended_headers():
                if header is None:
                    continue
                if (
                    getattr(header, "header_type", None)
                    in {"NEUEVWAV", "NEUEVFLT", "NEUEVLBL"}
                    and getattr(header, "packet_id", None) == self.electrode_id
                ):
                    headers[header.header_type] = header
            self._extended_header_cache = headers
        return self._extended_header_cache

    def get_waveform_scale(self) -> float:
        headers = self.get_extended_headers()
        wav_header = headers.get("NEUEVWAV")
        if wav_header is None:
            return 1.0
        if wav_header.dig_factor:
            return float(wav_header.dig_factor) / 1000.0
        if wav_header.stim_amp_dig_factor:
            return float(wav_header.stim_amp_dig_factor)
        return 1.0

    def get_segment_data(self, index: int) -> tuple[float, np.ndarray, int]:
        if index < 0 or index >= self.item_count:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid entity index: {index}",
            )

        packet_index = int(self.packet_data[index, 1])
        packet = self.parser.get_data_packet(packet_index)
        timestamp = float(packet.timestamp) / self.parser.timestamp_resolution
        waveform = np.array(packet.waveform, copy=True)
        scale = self.get_waveform_scale()
        if scale != 1.0:
            waveform = np.multiply(waveform, scale, dtype=np.float32)

        if packet.unit_class == 0:
            unit_id = 0
        elif packet.unit_class == 255:
            unit_id = 1
        else:
            unit_id = 1 << packet.unit_class
        return timestamp, waveform, unit_id

    def get_seg_source_info(self) -> SegSourceInfo:
        max_val = 8191.0
        min_val = -8191.0
        resolution = 1.0
        subsample_shift = 0.0
        location_x = 0.0
        location_y = 0.0
        location_z = 0.0
        location_user = 0.0
        high_freq_corner = 0.0
        high_freq_order = 0.0
        high_filter_type = "none"
        low_freq_corner = 0.0
        low_freq_order = 0.0
        low_filter_type = "none"
        probe_info = ""

        headers = self.get_extended_headers()
        wav_header = headers.get("NEUEVWAV")
        if wav_header is not None:
            probe_info = (
                f"module {wav_header.phys_conn}, pin {wav_header.conn_pin}"
            )
            if wav_header.dig_factor:
                resolution = wav_header.dig_factor * 1.0e-3

        flt_header = headers.get("NEUEVFLT")
        if flt_header is not None:
            high_freq_corner = float(flt_header.high_freq_corner) / 1000.0
            high_freq_order = flt_header.high_freq_order
            if flt_header.high_filter_type == 1:
                high_filter_type = "Butterworth"

            low_freq_corner = float(flt_header.low_freq_corner) / 1000.0
            low_freq_order = flt_header.low_freq_order
            if flt_header.low_filter_type == 1:
                low_filter_type = "Butterworth"

        return SegSourceInfo(
            min_val,
            max_val,
            resolution,
            subsample_shift,
            location_x,
            location_y,
            location_z,
            location_user,
            high_freq_corner,
            high_freq_order,
            high_filter_type,
            low_freq_corner,
            low_freq_order,
            low_filter_type,
            probe_info,
        )

    def get_index_by_time(self, time: float, flag: int = 0) -> int:
        return _search_packet_time(
            self.packet_data,
            self.item_count,
            self.parser.timestamp_resolution,
            time,
            flag,
        )

    def get_time_by_index(self, index: int) -> float:
        if index < 0 or index >= self.item_count:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid index: {index}",
            )
        return (
            float(self.packet_data[index, 0]) / self.parser.timestamp_resolution
        )


class EventEntity(Entity):
    """Digital event entity backed by NEV packets."""

    def __init__(self, parser: NevParser, mode: int, label: str = "") -> None:
        super().__init__(parser, 0)
        self.entity_type = EntityType.EVENT
        self.parser: NevParser
        self.mode: int = mode
        self._label = label

    @property
    def label(self) -> str:
        if self._label:
            return self._label
        return "serial" if self.mode == 129 else "digin"

    @label.setter
    def label(self, value: str) -> None:
        self._label = value

    def get_event_info(self) -> EventInfo:
        return EventInfo(
            EventType.BYTE,
            2,
            2,
            self.label,
        )

    def get_event_data(
        self, packet_index: int
    ) -> tuple[float, tuple[int, int, int, int, int, int]]:
        if packet_index < 0 or packet_index >= self.item_count:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid event index: {packet_index}",
            )

        source_packet_index = int(self.packet_data[packet_index, 1])
        packet = self.parser.get_data_packet(source_packet_index)
        data = (
            packet.digital_input,
            packet.input1,
            packet.input2,
            packet.input3,
            packet.input4,
            packet.input5,
        )
        timestamp = float(packet.timestamp) / self.parser.timestamp_resolution
        return timestamp, data

    def get_index_by_time(self, time: float, flag: int = 0) -> int:
        return _search_packet_time(
            self.packet_data,
            self.item_count,
            self.parser.timestamp_resolution,
            time,
            flag,
        )

    def get_time_by_index(self, index: int) -> float:
        if index < 0 or index >= self.item_count:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid index: {index}",
            )
        return (
            float(self.packet_data[index, 0]) / self.parser.timestamp_resolution
        )


class AnalogEntity(Entity):
    """Continuous analog entity backed by NSx files."""

    def __init__(
        self,
        parser: AnalogParser,
        electrode_id: int,
        units: str,
        channel_index: int,
        scale: float,
        electrode_label: str = "",
    ) -> None:
        super().__init__(parser, electrode_id)
        self.parser: AnalogParser
        self.entity_type = EntityType.ANALOG
        self.units: str = units
        self.channel_index: int = channel_index
        self.scale: float = (
            1.0 if getattr(self.parser, "is_float", False) else scale
        )
        self._label = electrode_label
        self.item_count = getattr(self.parser, "n_data_points", 0)

    @property
    def sample_freq(self) -> float:
        if self.parser.period == 0:
            return 0.0
        return self.parser.timestamp_resolution / self.parser.period

    @property
    def sample_rate(self) -> float:
        return self.sample_freq

    @sample_rate.setter
    def sample_rate(self, value: float) -> None:
        # Kept for backward compatibility with the partially ported API.
        del value

    @property
    def label(self) -> str:
        if self._label:
            return self._label
        return f"{self.electrode_id} - {int(self.sample_freq / 1000)} kS/s"

    @label.setter
    def label(self, value: str) -> None:
        self._label = value

    def get_analog_info(self) -> AnalogInfo:
        location_x = 0.0
        location_y = 0.0
        location_z = 0.0
        location_user = 0.0

        if self.parser.file_type == "NEURALSG":
            min_val = -8191.0
            max_val = 8191.0
            probe_info = f"periodic analog pin {self.electrode_id}"
            units = "V"
            high_freq_corner = 0.0
            high_freq_order = 0.0
            high_filter_type = ""
            low_freq_corner = 0.0
            low_freq_order = 0.0
            low_filter_type = ""
        else:
            header = self.parser.get_extended_header(self.channel_index)
            probe_info = f"This is channel {self.electrode_id}"
            high_freq_corner = float(header.high_freq_corner) / 1000.0
            high_freq_order = header.high_freq_order
            high_filter_type = (
                "Butterworth" if header.high_filter_type == 1 else "none"
            )
            low_freq_corner = float(header.low_freq_corner) / 1000.0
            low_freq_order = header.low_freq_order
            low_filter_type = (
                "Butterworth" if header.low_filter_type == 1 else "none"
            )
            min_val = header.min_analog_value
            max_val = header.max_analog_value
            units = header.units

        return AnalogInfo(
            self.sample_freq,
            min_val,
            max_val,
            units,
            self.scale,
            location_x,
            location_y,
            location_z,
            location_user,
            high_freq_corner,
            high_freq_order,
            high_filter_type,
            low_freq_corner,
            low_freq_order,
            low_filter_type,
            probe_info,
        )

    def get_analog_data(
        self,
        start_index: int = 0,
        index_count: Optional[int] = None,
        use_scale: bool = True,
    ) -> np.ndarray:
        waveform = self.parser.get_analog_data(
            self.channel_index, start_index, index_count
        )
        if not use_scale or self.scale == 1.0:
            return np.asarray(waveform)
        return np.multiply(waveform, self.scale, dtype=np.float32)

    def get_data(
        self,
        start_index: int = 0,
        count: Optional[int] = None,
    ) -> np.ndarray:
        return self.get_analog_data(start_index, count, use_scale=True)

    def get_extended_header(self) -> Optional[CC]:
        if self.parser.file_type == "NEURALSG":
            return None
        return self.parser.get_extended_header(self.channel_index)

    def get_index_by_time(self, time: float, flag: int = 0) -> int:
        if flag not in (-1, 0, 1):
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid flag value {flag}",
            )
        if self.item_count == 0:
            raise NeuroshareError(NSReturnTypes.NS_NODATA, "entity has no data")

        timestamps = np.arange(self.item_count, dtype=np.float64) / self.sample_freq
        if time < timestamps[0] and flag == -1:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"before first entry: {time}",
            )
        if time > timestamps[-1] and flag == 1:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"after last entry: {time}",
            )

        index = int(np.searchsorted(timestamps, time, side="left"))
        if index == 0:
            return 0
        if index >= self.item_count:
            return self.item_count - 1
        if flag == -1:
            return index - 1
        if flag == 1:
            return index

        left_delta = abs(timestamps[index - 1] - time)
        right_delta = abs(timestamps[index] - time)
        return index if right_delta < left_delta else index - 1

    def get_time_by_index(self, index: int) -> float:
        if index < 0 or index >= self.item_count:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid index: {index}",
            )
        return float(index) / self.sample_freq


class NeuralEntity(Entity):
    """Neural unit entity, grouped by segment electrode and unit class."""

    def __init__(
        self,
        parser: NevParser,
        electrode_id: int,
        unit_class: int,
        segment_entity: SegmentEntity,
    ) -> None:
        super().__init__(parser, electrode_id)
        self.parser: NevParser
        self.unit_class: int = unit_class
        self.segment_entity: SegmentEntity = segment_entity
        self.entity_type = EntityType.NEURAL

    @property
    def label(self) -> str:
        return self.segment_entity.label

    @label.setter
    def label(self, value: str) -> None:
        self.segment_entity.label = value

    def get_neural_info(self) -> NeuralInfo:
        probe_info = f"module {self.unit_class}, pin {self.electrode_id}"
        return NeuralInfo(self.electrode_id, self.unit_class, probe_info)

    def get_time_by_index(self, index: int) -> float:
        if self.item_count == 0:
            return self.segment_entity.get_time_by_index(index)
        if index < 0 or index >= self.item_count:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                f"invalid index: {index}",
            )
        return (
            float(self.packet_data[index, 0]) / self.parser.timestamp_resolution
        )

    def get_index_by_time(self, time: float, flag: int = 0) -> int:
        if self.item_count == 0:
            return self.segment_entity.get_index_by_time(time, flag)
        return _search_packet_time(
            self.packet_data,
            self.item_count,
            self.parser.timestamp_resolution,
            time,
            flag,
        )

    def get_spike_timestamps(self, seconds: bool = True) -> np.ndarray:
        _ensure_items(self)
        timestamps = self.packet_data[: self.item_count, 0].astype(np.float64)
        if seconds:
            timestamps /= self.parser.timestamp_resolution
        return timestamps

    def get_spike_waveforms(self) -> np.ndarray:
        _ensure_items(self)
        packet_indices = self.packet_data[: self.item_count, 1].astype(np.intp)
        packet_array = self.parser.get_packet_array()
        waveforms = np.array(packet_array[packet_indices]["waveform"], copy=True)
        scale = self.segment_entity.get_waveform_scale()
        if scale != 1.0:
            waveforms = np.multiply(waveforms, scale, dtype=np.float32)
        return waveforms
