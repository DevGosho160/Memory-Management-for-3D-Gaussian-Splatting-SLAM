"""Apply small, editable changes to the submitted PowerPoint without replacing its assets."""
import argparse
import re
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import escape
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MAIN = [1, 12, 2, 3, 4, 5, 6, 10, 11, 13, 14, 15, 16, 17, 20, *range(21, 31)]
APPENDIX = [7, 8, 9, 18, 19]

# Shape IDs from the submitted deck. Each tuple supplies one text run per old run.
EDITS = {
    12: {
        453: ("With the same memory controller, does", "learned Gaussian retention improve",
              "rendering, tracking, or throughput", "over the fitted linear policy?"),
        454: ("System gains use the reported fork baseline. Scorer gains use the linear arm.",),
    },
    21: {529: ("Offline Taylor ranking improves with the student",)},
    22: {536: ("ATE differs by at most 0.4 mm between scorers",)},
    23: {543: ("The PSNR difference reverses with budget",)},
    24: {550: ("1 GiB throughput falls from 0.38 to 0.26 FPS",)},
    25: {557: ("1 GiB peak process allocation falls about 28%",)},
    29: {
        564: ("System gains and policy limits",),
        565: ("System result on TUM fr1_desk",
              "Both policies finish at 0.25 and 0.50 GiB. At 1 GiB, peak process allocation falls about 28% and PSNR rises about 1 dB.",
              "What the scorer comparison shows",
              "The student ranks the offline proxy better. Online gains vary by cap. At 1 GiB the scorer did not run. Each cell is one trial."),
    },
}
TEXT = re.compile(r"<a:t>.*?</a:t>", re.DOTALL)
SHAPE = re.compile(r"<p:sp>.*?</p:sp>", re.DOTALL)


def edit_slide(xml, edits):
    seen = set()

    def replace_shape(match):
        shape = match.group()
        shape_id = int(re.search(r'<p:cNvPr id="(\d+)"', shape)[1])
        if shape_id not in edits:
            return shape
        replacement = edits[shape_id]
        if len(TEXT.findall(shape)) != len(replacement):
            raise ValueError(f"Unexpected text-run count in shape {shape_id}")
        seen.add(shape_id)
        values = iter(replacement)
        return TEXT.sub(lambda _: f"<a:t>{escape(next(values))}</a:t>", shape)

    output = SHAPE.sub(replace_shape, xml)
    if seen != edits.keys():
        raise ValueError("Expected slide shape is missing")
    return output


def reorder(xml, relationships):
    ns = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    targets = {rel.get("Id"): rel.get("Target") for rel in ElementTree.fromstring(relationships)}
    start, end = "<p:sldIdLst>", "</p:sldIdLst>"
    first = xml.index(start) + len(start)
    last = xml.index(end, first)
    items = re.findall(r"<p:sldId [^>]*/>", xml[first:last])
    ordered = {}
    for node in ElementTree.fromstring(xml).find("p:sldIdLst", ns):
        target = targets[node.get(f"{{{ns['r']}}}id")]
        number = int(re.fullmatch(r"slides/slide(\d+)\.xml", target)[1])
        xml_id = node.get("id")
        ordered[number] = next(item for item in items if f' id="{xml_id}"' in item)
    if set(ordered) != set(MAIN + APPENDIX) or len(items) != len(MAIN + APPENDIX):
        raise ValueError("Unexpected slide inventory in submitted deck")
    return xml[:first] + "".join(ordered[n] for n in MAIN + APPENDIX) + xml[last:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New PPTX path")
    parser.add_argument("--source", type=Path, default=next((ROOT / "final_report").glob("*.pptx")))
    args = parser.parse_args()
    presentation = "ppt/presentation.xml"
    with ZipFile(args.source) as source:
        changes = {presentation: reorder(source.read(presentation).decode(),
                                         source.read("ppt/_rels/presentation.xml.rels"))}
        for number, edits in EDITS.items():
            part = f"ppt/slides/slide{number}.xml"
            changes[part] = edit_slide(source.read(part).decode(), edits)
        for part in changes.values():
            ElementTree.fromstring(part)
        with ZipFile(args.output, "x") as output:
            for info in source.infolist():
                part = changes.get(info.filename)
                output.writestr(info, part.encode() if part is not None else source.read(info.filename))


if __name__ == "__main__":
    main()
