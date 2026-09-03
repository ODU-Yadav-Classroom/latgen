from pathlib import Path

import cheetah

LATTICE_PATH = Path(__file__).parent / "ARESlatticeStage3v1_9.json"


def load_ares_segment() -> cheetah.Segment:
    return cheetah.Segment.from_lattice_json(str(LATTICE_PATH))


if __name__ == "__main__":
    segment = load_ares_segment()
    print(f"Loaded ARES segment '{segment.name}' with {len(segment.elements)} elements")
    print(f"Total length: {segment.length.item():.3f} m")
