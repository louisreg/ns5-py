"""Basic example: opening and reading a bundled NS5 test file."""

from pathlib import Path

from ns5_py import EntityType, NSFile


DATA_FILE = (
    Path(__file__).resolve().parents[1]
    / "ns5_files"
    / "UA018_DEV_RC_MGM1_0001.ns5"
)


with NSFile(str(DATA_FILE)) as ns_file:
    file_info = ns_file.get_file_info()
    print(f"File type: {file_info.file_type}")
    print(f"Number of entities: {file_info.entity_count}")
    print(f"Total recording time: {file_info.time_span:.2f} seconds")

    for i, entity in enumerate(ns_file.entities):
        print(f"\nEntity {i}: {entity.label}")
        print(f"  Type: {EntityType.get_entity_string(entity.entity_type)}")
        print(f"  Items: {entity.item_count}")

    analog_entities = ns_file.get_analog_entities()
    if analog_entities:
        entity = analog_entities[0]
        print(f"\nReading first analog entity: {entity.label}")
        data = entity.get_data(start_index=0, count=10)
        print(f"  Sample rate: {entity.sample_rate} Hz")
        print(f"  First 10 samples: {data.tolist()}")
