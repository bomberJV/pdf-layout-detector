"""Read and write Pascal VOC annotation files (see template.xml)."""

import xml.etree.ElementTree as ET


def write_voc(path, image_filename, width, height, boxes, class_name="table"):
    """Write one VOC XML file.

    ``boxes`` are ``(xmin, ymin, xmax, ymax)`` in pixels. Only the image file
    name is stored, never a directory path.
    """
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = "."
    ET.SubElement(root, "filename").text = image_filename
    ET.SubElement(root, "path").text = image_filename
    source = ET.SubElement(root, "source")
    ET.SubElement(source, "database").text = "Synthetic"
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(int(width))
    ET.SubElement(size, "height").text = str(int(height))
    ET.SubElement(size, "depth").text = "3"
    ET.SubElement(root, "segmented").text = "0"
    for xmin, ymin, xmax, ymax in boxes:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = class_name
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        bndbox = ET.SubElement(obj, "bndbox")
        for tag, value in zip(("xmin", "ymin", "xmax", "ymax"), (xmin, ymin, xmax, ymax)):
            ET.SubElement(bndbox, tag).text = str(int(round(value)))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=False)


def read_voc(path):
    """Return ``(boxes, names)`` from a VOC XML file; boxes are float pixels."""
    root = ET.parse(path).getroot()
    boxes, names = [], []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        boxes.append([float(bb.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax")])
        names.append(obj.find("name").text)
    return boxes, names
