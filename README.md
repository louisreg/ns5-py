# ns5-py

Python 3 reader for Ripple Neuro `NS5` and `NEV` files, ported from the old `pyns` codebase with a stronger focus on fast bulk reads.

## Status

The current code works on the bundled sample files in [`ns5_files`](./ns5_files) and on the workflows this repo currently targets, but it is still **poorly tested** overall. Treat it as an actively evolving port rather than a fully battle-hardened library.

What is solid today:

- Python 3 package layout
- Fast `NS5` analog reads via `numpy.memmap`
- Basic `NEV` digital event parsing
- Entity-based API close to the historical `pyns` interface
- Regression tests against real sample files in `./ns5_files`

What still needs care:

- broader format coverage across more Ripple datasets
- more validation against legacy `pyns` behavior
- more edge-case testing for paused recordings and unusual headers

## Installation

```bash
git clone https://github.com/louisreg/ns5-py.git
cd ns5-py
pip install -e .
```

Dev dependencies:

```bash
pip install -e ".[dev]"
```

## Design Notes

This port currently prioritizes throughput over abstraction:

- `NS5` analog data is read through memory-mapped NumPy arrays
- scaling is applied lazily when requested
- multi-channel extraction is vectorized
- the code avoids a hard dependency on `numba`

For the datasets currently in the repo, this is already fast enough that I/O and array copies matter more than JIT compilation.

## Quick Start

```python
from pathlib import Path

from ns5_py import NSFile

data_file = Path("ns5_files") / "UA018_DEV_RC_MGM1_0001.ns5"

with NSFile(str(data_file)) as ns_file:
    info = ns_file.get_file_info()
    print(info.file_type)
    print(info.entity_count)

    analog = ns_file.get_analog_entities()[0]
    first_samples = analog.get_data(start_index=0, count=10)
    print(analog.label, analog.sample_rate, first_samples.tolist())
```

## API Snapshot

Main entry point:

```python
NSFile(filename, proc_single=False)
```

Useful methods:

- `get_file_info()` -> file metadata
- `get_entity(index)` -> one entity
- `get_entities()` -> iterator over all entities
- `get_entities_by_type(entity_type)` -> filtered entities
- `get_analog_entities()` -> typed analog entity list
- `get_event_entities()` -> typed event entity list
- `get_segment_data(start_index=0, count=None, channel_indexes=None, use_scale=True)` -> bulk analog block
- `get_data_range(start_time, end_time, channel_indexes=None, use_scale=True)` -> time-windowed analog block

Entity classes currently exposed:

- `AnalogEntity`
- `EventEntity`
- `SegmentEntity`
- `NeuralEntity`

## Example

Run the bundled example:

```bash
python examples/read_basic.py
```

The example uses a repo-relative path, so it works when launched from the project root.

## Testing

The current regression suite uses the real files in `./ns5_files`:

```bash
pytest
```

At the moment, passing tests should be read as "works on the sample files we have", not as a guarantee that every Ripple file variant is covered.

## Project Layout

```text
ns5-py/
├── src/ns5_py/
│   ├── __init__.py
│   ├── nsentity.py
│   ├── nsexceptions.py
│   ├── nsfile.py
│   └── nsparser.py
├── examples/
├── ns5_files/
└── tests/
```

## License

GNU General Public License v3.0. See [LICENSE](./LICENSE).

Original `pyns` library by Ripple LLC.
