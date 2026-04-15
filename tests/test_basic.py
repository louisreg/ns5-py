"""Regression tests for the Python 3 NS5/NEV reader."""

from pathlib import Path

import pytest


DATA_DIR = Path(__file__).resolve().parents[1] / "ns5_files"
FILE_1 = DATA_DIR / "UA018_DEV_RC_MGM1_0001.ns5"
FILE_2 = DATA_DIR / "UA018_DEV_RC_MGM1_0002.ns5"


class TestNSFile:
    """Tests for the high-level NSFile API."""

    def test_import(self):
        from ns5_py import EntityType, NSFile

        assert NSFile is not None
        assert EntityType is not None

    def test_entity_types(self):
        from ns5_py import EntityType

        assert EntityType.UNKNOWN == 0
        assert EntityType.EVENT == 1
        assert EntityType.ANALOG == 2
        assert EntityType.SEGMENT == 3
        assert EntityType.NEURAL == 4

        # Keep the legacy pyns aliases available too.
        assert EntityType.analog == EntityType.ANALOG
        assert EntityType.event == EntityType.EVENT

    def test_entity_type_strings(self):
        from ns5_py import EntityType

        assert EntityType.get_entity_string(EntityType.ANALOG) == "analog"
        assert EntityType.get_entity_string(EntityType.NEURAL) == "neural"
        assert EntityType.get_entity_string(EntityType.EVENT) == "event"

    def test_neuroshare_error(self):
        from ns5_py import NSReturnTypes, NeuroshareError

        error = NeuroshareError(NSReturnTypes.NS_BADFILE, "Test error")
        assert error.error_code == NSReturnTypes.NS_BADFILE
        assert "Test error" in str(error)

    def test_real_file_info_and_entities(self):
        from ns5_py import EntityType, NSFile

        with NSFile(str(FILE_1)) as ns_file:
            file_info = ns_file.get_file_info()

            assert file_info.file_type == "NEURALEV+ NEURAL"
            assert file_info.entity_count == 31
            assert file_info.time_span == pytest.approx(7.022)

            analog_entities = ns_file.get_entities_by_type(EntityType.ANALOG)
            event_entities = ns_file.get_entities_by_type(EntityType.EVENT)
            neural_entities = ns_file.get_entities_by_type(EntityType.NEURAL)

            assert len(analog_entities) == 30
            assert len(event_entities) == 1
            assert len(neural_entities) == 0

            first_analog = analog_entities[0]
            assert first_analog.label.strip() == "Tr0"
            assert first_analog.sample_freq == pytest.approx(30000.0)
            assert first_analog.item_count == 210660

            raw = first_analog.get_analog_data(0, 10, use_scale=False)
            assert raw.tolist() == [-17, -14, -17, -18, -20, -16, -15, -17, -17, -17]

            scaled = first_analog.get_data(0, 3)
            assert scaled.tolist() == pytest.approx(
                [-2.5935545, -2.1358683, -2.5935545]
            )

            event_entity = event_entities[0]
            assert event_entity.item_count == 16
            event_time, event_data = event_entity.get_event_data(0)
            assert event_time == pytest.approx(17 / 30000)
            assert event_data == (0, 32767, 0, 0, 0, 0)

    def test_multi_channel_block_read(self):
        from ns5_py import NSFile

        with NSFile(str(FILE_1)) as ns_file:
            block = ns_file.get_segment_data(0, 5, use_scale=False)
            assert block.shape == (5, 30)
            assert block[0, :5].tolist() == [-17, -16, -42, -46, -64]

            time_block = ns_file.get_data_range(0.0, 0.001, use_scale=False)
            assert time_block.shape == (30, 30)
            assert time_block[0, :5].tolist() == [-17, -16, -42, -46, -64]

    def test_second_file_is_readable(self):
        from ns5_py import EntityType, NSFile

        with NSFile(str(FILE_2)) as ns_file:
            file_info = ns_file.get_file_info()
            analog_entities = ns_file.get_entities_by_type(EntityType.ANALOG)

            assert file_info.time_span == pytest.approx(7.074)
            assert len(analog_entities) == 30
            assert analog_entities[0].item_count == 212220


class TestParsers:
    """Tests for parser imports and construction helpers."""

    def test_parser_import(self):
        from ns5_py import NevParser, Nsx22Parser, ParserFactory

        assert ParserFactory is not None
        assert NevParser is not None
        assert Nsx22Parser is not None
