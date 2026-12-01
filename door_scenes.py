"""Physical configurations of the tabletop lever door. All lengths are in metres."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DoorScene:
    name: str
    split: str
    height_offset: float
    lever_length: float
    spring: float          # N m / rad
    hinge_friction: float  # N m
    follower: float        # metres of bolt travel per radian
    panel_rgb: str


SCENES = {s.name: s for s in (
    DoorScene("door01", "train",  0.000, .130, 3.0, .020, .0260, ".25 .48 .61"),
    DoorScene("door02", "train", -.020, .120, 2.4, .015, .0270, ".57 .39 .23"),
    DoorScene("door03", "train",  .020, .140, 3.5, .035, .0250, ".48 .51 .45"),
    DoorScene("door04", "train", -.010, .140, 2.8, .050, .0265, ".37 .24 .17"),
    DoorScene("door05", "train",  .010, .122, 3.3, .025, .0275, ".72 .69 .61"),
    DoorScene("door06", "train",  .015, .135, 2.5, .045, .0255, ".34 .43 .36"),
    DoorScene("door07", "val",   -.015, .125, 3.1, .032, .0268, ".45 .34 .27"),
    DoorScene("door08", "val",    .018, .138, 2.7, .040, .0252, ".58 .62 .65"),
    DoorScene("door09", "test",   .005, .118, 3.4, .047, .0258, ".44 .50 .55"),
    DoorScene("door10", "test",  -.018, .142, 2.6, .022, .0272, ".61 .48 .33"),
)}

# Interleave splits so even a short collection can exercise all three loaders.
ORDER = ("door01", "door07", "door09", "door02", "door03", "door08", "door10", "door04", "door05", "door06")


def scene_for(index):
    return SCENES[ORDER[index % len(ORDER)]]
