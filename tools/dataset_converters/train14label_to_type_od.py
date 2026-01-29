#!/usr/bin/env python3
"""Convert train14label.json (COCO format) to type-based OD format.

This script converts the Stanford Car train14label.json file from COCO format
to the OD (Object Detection) format with 14 car type categories.

OD format: One JSON object per line
{
    "filename": "00001.jpg",
    "width": 600,
    "height": 400,
    "detection": {
        "instances": [{
            "bbox": [x_min, y_min, x_max, y_max],
            "label": <type_id>
        }]
    }
}

Usage:
    python tools/dataset_converters/train14label_to_type_od.py \\
        /home/david/mmdetection/data/StanfordCar
"""

import argparse
import json
import os


def convert_coco_to_od(input_file, output_file, label_map_file):
    """Convert COCO format to OD format.

    Args:
        input_file (str): Path to input COCO format JSON file
        output_file (str): Path to output OD format file
        label_map_file (str): Path to type label mapping JSON
    """
    # Load label map (type_id -> type_name)
    with open(label_map_file, 'r') as f:
        label_map = json.load(f)

    # Create reverse mapping (type_name -> label_id)
    type_to_label = {v: int(k) for k, v in label_map.items()}

    print(f"Type label mapping loaded: {len(type_to_label)} types")

    # Load COCO format data
    with open(input_file, 'r') as f:
        coco_data = json.load(f)

    print(f"Loaded COCO data:")
    print(f"  Images: {len(coco_data['images'])}")
    print(f"  Annotations: {len(coco_data['annotations'])}")
    print(f"  Categories: {len(coco_data['categories'])}")

    # Create category_id to type_name mapping
    cat_id_to_name = {cat['id']: cat['name'] for cat in coco_data['categories']}

    # Verify all categories are in the label map
    for cat_id, cat_name in cat_id_to_name.items():
        if cat_name not in type_to_label:
            print(f"WARNING: Category '{cat_name}' not found in label map!")

    # Create image_id to image info mapping
    image_dict = {img['id']: img for img in coco_data['images']}

    # Group annotations by image_id
    image_annotations = {}
    for anno in coco_data['annotations']:
        image_id = anno['image_id']
        if image_id not in image_annotations:
            image_annotations[image_id] = []
        image_annotations[image_id].append(anno)

    # Convert to OD format and write
    output_count = 0
    with open(output_file, 'w') as f:
        for image_id, image_info in image_dict.items():
            # Get annotations for this image
            annos = image_annotations.get(image_id, [])

            if not annos:
                print(f"WARNING: Image {image_info['file_name']} has no annotations")
                continue

            # Convert annotations to OD format
            instances = []
            for anno in annos:
                # COCO bbox: [x, y, width, height]
                # OD bbox: [x_min, y_min, x_max, y_max]
                x, y, w, h = anno['bbox']
                bbox = [int(x), int(y), int(x + w), int(y + h)]

                # Get category name and convert to label ID
                cat_name = cat_id_to_name[anno['category_id']]
                label = type_to_label[cat_name]

                instances.append({
                    "bbox": bbox,
                    "label": label
                })

            # Create OD format entry
            od_entry = {
                "filename": image_info['file_name'],
                "width": image_info['width'],
                "height": image_info['height'],
                "detection": {
                    "instances": instances
                }
            }

            # Write as single line JSON
            f.write(json.dumps(od_entry) + '\n')
            output_count += 1

    print(f"\nConversion complete!")
    print(f"  Output file: {output_file}")
    print(f"  Total images: {output_count}")


def main():
    parser = argparse.ArgumentParser(
        description='Convert train14label.json to type-based OD format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        'data_root',
        type=str,
        help='Stanford Car dataset root path'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='annotations/train14label.json',
        help='Input COCO format file (relative to data_root)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='annotations/train14label_type_OD.json',
        help='Output OD format file (relative to data_root)'
    )
    parser.add_argument(
        '--label-map',
        type=str,
        default='annotations/stanford_car_label_map_type.json',
        help='Type label mapping file (relative to data_root)'
    )

    args = parser.parse_args()

    # Build full paths
    input_file = os.path.join(args.data_root, args.input)
    output_file = os.path.join(args.data_root, args.output)
    label_map_file = os.path.join(args.data_root, args.label_map)

    # Check if input files exist
    if not os.path.exists(input_file):
        print(f"ERROR: Input file not found: {input_file}")
        return 1

    if not os.path.exists(label_map_file):
        print(f"ERROR: Label map file not found: {label_map_file}")
        return 1

    # Run conversion
    convert_coco_to_od(input_file, output_file, label_map_file)

    return 0


if __name__ == '__main__':
    exit(main())
