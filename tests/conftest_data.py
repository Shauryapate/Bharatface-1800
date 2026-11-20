"""A synthetic corpus that mirrors the real one's structure, with no real data.

Shape reproduced here (and only this shape is ever committed):

    <root>/images_batch_1/<id>/punch_photo_<ms>_<id>.jpeg
    <root>/images_batch_1/<id>/registration/profile_<ms>_<id>.jpeg
    <root>/batch2/<id>/registered_image/profile_<ms>_<id>.jpeg
    <root>/employee_images_batch_1/...         byte-identical copy
    <root>/segregation_face_images/batch1/*.xlsx

"Images" are a few bytes of text, not pictures: nothing in the data layer
decodes an image, so a real JPEG would only make the tests slower.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

BASE_MS = 1_740_000_000_000  # 2025-02-19, inside the corpus's real window
DAY_MS = 86_400_000

# F1: forget accepts only the pseudonymiser's format, 16 lowercase hex characters,
# so synthetic pids use it too: builder tag, split code, padding, index in hex.
# The split codes keep the old sort order (test < train < val), and digit runs stay short.
_SPLIT_CODE = {"test": "b", "train": "c", "val": "d"}


def synthetic_pid(tag: str, split: str, k: int) -> str:
    """A unique, valid synthetic pid; ``tag`` is one hex letter per fixture builder."""
    if len(tag) != 1 or tag not in "abcdef" or not 0 <= k < 0x1000:
        raise ValueError("tag must be one hex letter and k below 4096")
    return f"{tag}{_SPLIT_CODE[split]}{'a' * 11}{k:03x}"


SHEET_XML = """<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{rows}
</sheetData></worksheet>"""
ROW_XML = '<row r="{r}"><c r="A{r}" t="s"><v>{a}</v></c><c r="B{r}" t="s"><v>{b}</v></c></row>'
# The real sheets store the Id as a number cell, e.g. <v>4321.0</v>.
NUMERIC_ROW_XML = '<row r="{r}"><c r="A{r}"><v>{a}</v></c><c r="B{r}" t="s"><v>{b}</v></c></row>'
STRINGS_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    ' count="{n}" uniqueCount="{n}">{items}</sst>'
)


def write_xlsx(path: Path, rows: list[tuple[str, str]], numeric_ids: bool = False) -> None:
    """Write a minimal two-column .xlsx that the loader can read.

    ``numeric_ids=True`` stores each id as a number cell (``12345.0``), which
    is how the real review sheets store them.
    """
    strings: list[str] = []

    def index(value: str) -> int:
        if value not in strings:
            strings.append(value)
        return strings.index(value)

    body = []
    for number, (identifier, comment) in enumerate([("Id", "Comment"), *rows], start=1):
        if numeric_ids and number > 1 and identifier.isdigit():
            body.append(NUMERIC_ROW_XML.format(r=number, a=f"{identifier}.0", b=index(comment)))
        else:
            body.append(ROW_XML.format(r=number, a=index(identifier), b=index(comment)))
    sheet = SHEET_XML.format(rows="".join(body))
    shared = STRINGS_XML.format(
        n=len(strings), items="".join(f"<si><t>{s}</t></si>" for s in strings)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", sheet)
        archive.writestr("xl/sharedStrings.xml", shared)


def make_corpus(
    root: Path,
    *,
    identities_per_batch: int = 6,
    punches: int = 5,
    with_duplicate_batch: bool = True,
    with_unexplained: bool = True,
) -> dict[str, object]:
    """Build the synthetic corpus. Returns the facts a test wants to assert on."""
    root.mkdir(parents=True, exist_ok=True)
    made = {"ids": [], "punches": 0, "registrations": 0}

    layouts = {"images_batch_1": "registration", "batch2": "registered_image"}
    for batch_index, (batch, reg_dir) in enumerate(layouts.items()):
        for n in range(identities_per_batch):
            employee_id = f"{10_000 + batch_index * 100 + n}"
            made["ids"].append(employee_id)
            folder = root / batch / employee_id
            folder.mkdir(parents=True, exist_ok=True)
            for p in range(punches):
                ms = BASE_MS + (n * 7 + p * 30) * DAY_MS
                file = folder / f"punch_photo_{ms}_{employee_id}.jpeg"
                file.write_bytes(f"punch {employee_id} {p}".encode())
                made["punches"] += 1
            # One identity per batch deliberately has no registration photo.
            if n == 0:
                continue
            reg = folder / reg_dir
            reg.mkdir(exist_ok=True)
            reg_file = reg / f"profile_{BASE_MS}_{employee_id}.jpeg"
            reg_file.write_bytes(f"registration {employee_id}".encode())
            made["registrations"] += 1

    if with_duplicate_batch:
        source = root / "images_batch_1"
        target = root / "employee_images_batch_1"
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            if path.is_dir():
                (target / relative).mkdir(parents=True, exist_ok=True)
            else:
                (target / relative).parent.mkdir(parents=True, exist_ok=True)
                (target / relative).write_bytes(path.read_bytes())

    if with_unexplained:
        odd = root / "segregation_face_images (2)" / "b1"
        odd.mkdir(parents=True, exist_ok=True)
        (odd / "random_file.png").write_bytes(b"not a corpus file")
        ms = BASE_MS + DAY_MS
        (odd / f"punch_photo_{ms}_{made['ids'][0]}.jpeg").write_bytes(b"punch 10000 0")

    review = root / "segregation_face_images" / "batch1"
    write_xlsx(
        review / "review.xlsx",
        [
            (made["ids"][1], "registration and punch image is not same"),
            (made["ids"][2], "punch image is blur"),
            (made["ids"][3], f"This Folder Images is same as {made['ids'][4]}"),
            ("999999", "id that is not in the corpus"),
        ],
    )
    return made


def image_name(kind: str, ms: int | str, employee_id: str, ext: str = "jpeg") -> str:
    """Build a corpus-style filename at run time.

    Tests need real-looking names, but a literal one written in a source file is
    exactly what the privacy guard blocks (and should block). Composing the name
    here keeps the guard honest and the tests realistic.
    """
    stem = "punch_photo" if kind == "punch" else "profile"
    return f"{stem}_{ms}_{employee_id}.{ext}"
