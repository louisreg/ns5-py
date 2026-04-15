"""High-level file interface for Neuroshare-compatible recordings."""

from __future__ import annotations

import datetime
import os
from collections import namedtuple
from glob import glob
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterator, Literal, Optional, Sequence, overload

import numpy as np

from .nsexceptions import NeuroshareError, NSReturnTypes
from .nsentity import (
    AnalogEntity,
    Entity,
    EntityType,
    EventEntity,
    NeuralEntity,
    SegmentEntity,
)
from .nsparser import ParserFactory

if TYPE_CHECKING:
    from .nsparser import NSParser, Nsx21Parser, Nsx22Parser

FileInfo = namedtuple(
    "FileInfo",
    (
        "file_type entity_count timestamp_resolution time_span app_name "
        "time_year time_month time_day time_hour time_min time_sec "
        "time_millisec comment"
    ),
)


class FileData:
    """Internal per-file state tracked by NSFile."""

    def __init__(self, parser: NSParser) -> None:
        self.parser: NSParser = parser
        self.time_span: float = 0.0

    @property
    def file_type(self) -> str:
        return self.parser.file_type

    @property
    def name(self) -> str:
        return self.parser.name

    @property
    def extension(self) -> str:
        return Path(self.parser.name).suffix.lower().lstrip(".")


class NSFile:
    """Load a Neuroshare recording and expose its entities."""

    def __init__(
        self,
        filename: str,
        proc_single: bool = False,
        use_mmap: bool = False,
        lazy_load: bool = True,
    ) -> None:
        del use_mmap
        del lazy_load

        self.name = os.path.basename(filename)
        if "." in self.name:
            self.name = self.name[: self.name.rfind(".")]

        self.path = os.path.dirname(filename) or "."
        self._files: list[FileData] = []
        self.entities: list[Entity] = []

        for filepath in self._discover_files(filename, proc_single):
            parser = ParserFactory(filepath)
            file_data = FileData(parser)
            self._files.append(file_data)
            self._load_entities(file_data)

        self._organize_entities()

    def _discover_files(self, filename: str, proc_single: bool) -> list[str]:
        if proc_single:
            if not os.path.exists(filename):
                raise NeuroshareError(
                    NSReturnTypes.NS_BADFILE,
                    f"input file does not exist: {filename}",
                )
            return [filename]

        base, _ = os.path.splitext(filename)
        nev_files = glob(f"{base}.nev")
        nsx_files = glob(f"{base}.ns[1-9]") + glob(f"{base}.nf3")
        file_list = sorted(nev_files) + sorted(nsx_files)
        if not file_list:
            raise NeuroshareError(
                NSReturnTypes.NS_BADFILE,
                f"could not find any .nev or .nsx files matching {filename}",
            )
        return file_list

    def _load_entities(self, file_data: FileData) -> None:
        parser = file_data.parser
        if parser.file_type == "NEURALEV":
            self._load_neuralev(file_data)
        elif parser.file_type == "NEURALSG":
            self._load_nsx21(file_data)
        elif parser.file_type in {"NEURALCD", "NEUCDFLT"}:
            self._load_nsx22(file_data)
        else:
            raise NeuroshareError(
                NSReturnTypes.NS_BADFILE,
                f"unknown file type: {parser.file_type}",
            )

    def _load_neuralev(self, file_data: FileData) -> None:
        parser = file_data.parser
        segment_entities: Dict[int, SegmentEntity] = {}
        deferred_labels: Dict[int, str] = {}
        event_labels: Dict[int, str] = {}

        for header in parser.get_extended_headers():
            if header is None:
                continue

            if header.header_type == "NEUEVWAV":
                entity = segment_entities.get(header.packet_id)
                if entity is None:
                    entity = SegmentEntity(parser, header.packet_id)
                    segment_entities[header.packet_id] = entity
                    self.entities.append(entity)
            elif header.header_type == "NEUEVLBL":
                entity = segment_entities.get(header.packet_id)
                if entity is None:
                    deferred_labels[header.packet_id] = header.label
                else:
                    entity.label = header.label
            elif header.header_type == "DIGLABEL" and header.label:
                event_labels[header.mode] = header.label

        for electrode_id, label in deferred_labels.items():
            entity = segment_entities.get(electrode_id)
            if entity is not None:
                entity.label = label

        packets = parser.get_packet_array()
        if packets.shape[0] == 0:
            return

        timestamps = packets["timestamp"]
        packet_ids = packets["packet_id"]
        units = packets["unit"]

        spike_electrodes = np.unique(packet_ids[packet_ids > 0]).astype(np.int64)
        for electrode_id in spike_electrodes:
            electrode_id = int(electrode_id)
            if electrode_id not in segment_entities:
                entity = SegmentEntity(parser, electrode_id)
                segment_entities[electrode_id] = entity
                self.entities.append(entity)

        for electrode_id in sorted(segment_entities):
            entity = segment_entities[electrode_id]
            indices = np.flatnonzero(packet_ids == electrode_id).astype(np.uint32)
            if indices.size == 0:
                entity.packet_data = np.empty((0, 2), dtype=np.uint32)
                entity.item_count = 0
                continue
            packet_data = np.empty((indices.size, 2), dtype=np.uint32)
            packet_data[:, 0] = timestamps[indices]
            packet_data[:, 1] = indices
            entity.packet_data = packet_data
            entity.item_count = indices.size

            if electrode_id > 5120:
                continue

            electrode_units = units[indices]
            for unit_class in np.unique(electrode_units).astype(np.int64):
                unit_class = int(unit_class)
                unit_indices = indices[electrode_units == unit_class]
                neural_entity = NeuralEntity(
                    parser, electrode_id, unit_class, entity
                )
                neural_packet_data = np.empty(
                    (unit_indices.size, 2), dtype=np.uint32
                )
                neural_packet_data[:, 0] = timestamps[unit_indices]
                neural_packet_data[:, 1] = unit_indices
                neural_entity.packet_data = neural_packet_data
                neural_entity.item_count = unit_indices.size
                self.entities.append(neural_entity)

        event_reasons = np.unique(units[packet_ids == 0]).astype(np.int64)
        for reason in sorted(event_reasons):
            reason = int(reason)
            indices = np.flatnonzero(
                np.logical_and(packet_ids == 0, units == reason)
            ).astype(np.uint32)
            event_entity = EventEntity(
                parser, reason, label=event_labels.get(reason, "")
            )
            packet_data = np.empty((indices.size, 2), dtype=np.uint32)
            packet_data[:, 0] = timestamps[indices]
            packet_data[:, 1] = indices
            event_entity.packet_data = packet_data
            event_entity.item_count = indices.size
            self.entities.append(event_entity)

        file_data.time_span = float(int(timestamps[-1])) / parser.timestamp_resolution

    def _load_nsx21(self, file_data: FileData) -> None:
        parser = file_data.parser
        header = parser.get_basic_header()
        for channel_index, electrode_id in enumerate(header.channel_id):
            entity = AnalogEntity(
                parser,
                int(electrode_id),
                "V",
                channel_index,
                1.0,
            )
            self.entities.append(entity)
        file_data.time_span = parser.time_span

    def _load_nsx22(self, file_data: FileData) -> None:
        parser = file_data.parser
        for channel_index, header in enumerate(parser.get_extended_headers()):
            scale = 1.0
            dig_range = header.max_dig_value - header.min_dig_value
            if dig_range != 0:
                scale = float(
                    header.max_analog_value - header.min_analog_value
                ) / dig_range

            entity = AnalogEntity(
                parser,
                int(header.electrode_id),
                header.units,
                channel_index,
                scale,
                header.electrode_label,
            )
            self.entities.append(entity)
        file_data.time_span = parser.time_span

    def _organize_entities(self) -> None:
        neural_entities = [
            entity
            for entity in self.entities
            if entity.entity_type == EntityType.NEURAL
        ]
        self.entities = [
            entity
            for entity in self.entities
            if entity.entity_type != EntityType.NEURAL
        ]

        analog_entities = [
            entity
            for entity in self.entities
            if entity.entity_type == EntityType.ANALOG
        ]
        self.entities = [
            entity
            for entity in self.entities
            if entity.entity_type != EntityType.ANALOG
        ]

        if analog_entities:
            sample_freqs = sorted({entity.sample_freq for entity in analog_entities})
            insert_index = (
                max(
                    (
                        index
                        for index, entity in enumerate(self.entities)
                        if entity.entity_type
                        in (EntityType.SEGMENT, EntityType.EVENT)
                    ),
                    default=-1,
                )
                + 1
            )
            for freq in sample_freqs:
                for entity in analog_entities:
                    if entity.sample_freq == freq:
                        self.entities.insert(insert_index, entity)
                        insert_index += 1

        self.entities.extend(neural_entities)

    def get_file_data(self, ext: str) -> Optional[FileData]:
        want_ext = ext.lower().lstrip(".")
        for file_data in self._files:
            if file_data.extension == want_ext:
                return file_data
        return None

    def has_file_type(self, file_type: str) -> bool:
        return any(file_data.file_type == file_type for file_data in self._files)

    def get_entity_count(self) -> int:
        return len(self.entities)

    def get_time(self) -> datetime.datetime:
        info = self.get_file_info()
        return datetime.datetime(
            info.time_year,
            info.time_month,
            info.time_day,
            info.time_hour,
            info.time_min,
            info.time_sec,
            info.time_millisec * 1000,
            datetime.timezone.utc,
        )

    @overload
    def get_entities(self, entity_type: None = None) -> Iterator[Entity]:
        ...

    @overload
    def get_entities(
        self, entity_type: Literal[1]
    ) -> Iterator[EventEntity]:
        ...

    @overload
    def get_entities(
        self, entity_type: Literal[2]
    ) -> Iterator[AnalogEntity]:
        ...

    @overload
    def get_entities(
        self, entity_type: Literal[3]
    ) -> Iterator[SegmentEntity]:
        ...

    @overload
    def get_entities(
        self, entity_type: Literal[4]
    ) -> Iterator[NeuralEntity]:
        ...

    @overload
    def get_entities(self, entity_type: int) -> Iterator[Entity]:
        ...

    def get_entities(
        self, entity_type: Optional[int] = None
    ) -> Iterator[Entity]:
        for entity in self.entities:
            if entity_type is None or entity.entity_type == entity_type:
                yield entity

    @overload
    def get_entities_by_type(
        self, entity_type: Literal[1]
    ) -> list[EventEntity]:
        ...

    @overload
    def get_entities_by_type(
        self, entity_type: Literal[2]
    ) -> list[AnalogEntity]:
        ...

    @overload
    def get_entities_by_type(
        self, entity_type: Literal[3]
    ) -> list[SegmentEntity]:
        ...

    @overload
    def get_entities_by_type(
        self, entity_type: Literal[4]
    ) -> list[NeuralEntity]:
        ...

    @overload
    def get_entities_by_type(self, entity_type: int) -> list[Entity]:
        ...

    def get_entities_by_type(self, entity_type: int) -> list[Entity]:
        return list(self.get_entities(entity_type))

    def get_analog_entities(self) -> list[AnalogEntity]:
        return self.get_entities_by_type(EntityType.ANALOG)

    def get_event_entities(self) -> list[EventEntity]:
        return self.get_entities_by_type(EntityType.EVENT)

    def get_segment_entities(self) -> list[SegmentEntity]:
        return self.get_entities_by_type(EntityType.SEGMENT)

    def get_neural_entities(self) -> list[NeuralEntity]:
        return self.get_entities_by_type(EntityType.NEURAL)

    def get_entity(self, entity_index: int) -> Entity:
        try:
            return self.entities[entity_index]
        except IndexError as exc:
            raise NeuroshareError(
                NSReturnTypes.NS_BADENTITY,
                f"invalid entity index: {entity_index}",
            ) from exc

    def get_file_info(self) -> FileInfo:
        file_type = ""
        timestamp_resolution = 0.0
        time_span = 0.0
        year = month = day = 0
        hour = minute = second = millisec = 0
        app_name = ""
        comment = ""

        if self.has_file_type("NEURALEV"):
            file_type = "NEURALEV"
            if self.has_file_type("NEURALCD") or self.has_file_type("NEURALSG"):
                file_type = "NEURALEV+ NEURAL"
        elif self.has_file_type("NEURALCD") or self.has_file_type("NEURALSG"):
            file_type = "NEURAL"

        for file_data in self._files:
            if file_data.time_span > time_span:
                time_span = file_data.time_span

            header = file_data.parser.get_basic_header()
            if getattr(header, "header_type", "") == "NEURALEV":
                year = header.time_origin.year
                month = header.time_origin.month
                day = header.time_origin.day
                hour = header.time_origin.hour
                minute = header.time_origin.minute
                second = header.time_origin.second
                millisec = header.time_origin.microsecond // 1000
                if header.sample_resolution:
                    timestamp_resolution = 1.0 / header.sample_resolution
                app_name = header.application
                comment = header.comment

        return FileInfo(
            file_type,
            self.get_entity_count(),
            timestamp_resolution,
            time_span,
            app_name,
            year,
            month,
            day,
            hour,
            minute,
            second,
            millisec,
            comment,
        )

    def _get_primary_analog_group(
        self, channel_indexes: Optional[Sequence[int]] = None
    ) -> tuple[Nsx21Parser | Nsx22Parser, list[AnalogEntity]]:
        analog_entities = self.get_analog_entities()
        if not analog_entities:
            raise NeuroshareError(
                NSReturnTypes.NS_NODATA,
                "file does not contain analog data",
            )

        primary_parser = analog_entities[0].parser
        analog_entities = [
            entity for entity in analog_entities if entity.parser is primary_parser
        ]

        if channel_indexes is None:
            return primary_parser, analog_entities

        selected: list[AnalogEntity] = []
        for index in channel_indexes:
            if index < 0 or index >= len(analog_entities):
                raise NeuroshareError(
                    NSReturnTypes.NS_BADINDEX,
                    f"invalid analog entity index: {index}",
                )
            selected.append(analog_entities[index])
        return primary_parser, selected

    def get_segment_data(
        self,
        start_index: int = 0,
        count: Optional[int] = None,
        channel_indexes: Optional[Sequence[int]] = None,
        use_scale: bool = True,
    ) -> np.ndarray:
        parser, entities = self._get_primary_analog_group(channel_indexes)
        if count is None:
            count = entities[0].item_count - start_index
        parser_channels = [entity.channel_index for entity in entities]

        if hasattr(parser, "get_analog_data_block"):
            data = parser.get_analog_data_block(start_index, count, parser_channels)
        else:
            data = np.column_stack(
                [
                    parser.get_analog_data(entity.channel_index, start_index, count)
                    for entity in entities
                ]
            )

        data = np.asarray(data)
        if data.ndim == 1:
            data = data[:, np.newaxis]

        if use_scale:
            scales = np.asarray([entity.scale for entity in entities], dtype=np.float32)
            data = np.multiply(data, scales, dtype=np.float32)
        return data

    def get_data_range(
        self,
        start_time: float,
        end_time: float,
        channel_indexes: Optional[Sequence[int]] = None,
        use_scale: bool = True,
    ) -> np.ndarray:
        parser, entities = self._get_primary_analog_group(channel_indexes)
        del parser
        sample_rate = entities[0].sample_freq
        if end_time < start_time:
            raise NeuroshareError(
                NSReturnTypes.NS_BADINDEX,
                "end_time must be greater than or equal to start_time",
            )
        start_index = int(round(start_time * sample_rate))
        count = int(round((end_time - start_time) * sample_rate))
        return self.get_segment_data(
            start_index=start_index,
            count=count,
            channel_indexes=channel_indexes,
            use_scale=use_scale,
        )

    def __enter__(self) -> NSFile:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        for file_data in self._files:
            file_data.parser.close()

    def __repr__(self) -> str:
        info = self.get_file_info()
        return (
            f"NSFile(name='{self.name}', type='{info.file_type}', "
            f"entities={info.entity_count}, time_span={info.time_span:.2f}s)"
        )
