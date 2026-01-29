#!/usr/bin/env python3
"""
Convert JSONL format annotations to COCO format for Stanford Cars dataset.
"""

import json
import argparse
from pathlib import Path
from datetime import datetime


def convert_jsonl_to_coco(jsonl_file, output_file, categories):
    """
    Convert JSONL format to COCO format.

    Args:
        jsonl_file: Path to input JSONL file
        output_file: Path to output COCO JSON file
        categories: List of category names
    """

    # Initialize COCO format structure
    coco_data = {
        "info": {
            "description": "Stanford Cars Dataset in COCO format",
            "version": "1.0",
            "year": 2024,
            "contributor": "Converted from JSONL",
            "date_created": datetime.now().isoformat()
        },
        "licenses": [
            {
                "id": 1,
                "name": "Unknown",
                "url": ""
            }
        ],
        "categories": [],
        "images": [],
        "annotations": []
    }

    # Create categories
    for i, cat_name in enumerate(categories):
        coco_data["categories"].append({
            "id": i + 1,  # COCO categories start from 1
            "name": cat_name,
            "supercategory": "vehicle"
        })

    # Process JSONL file
    image_id = 1
    annotation_id = 1

    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():  # Skip empty lines
                data = json.loads(line.strip())

                # Add image info
                image_info = {
                    "id": image_id,
                    "file_name": data["filename"],
                    "width": data["width"],
                    "height": data["height"],
                    "license": 1,
                    "flickr_url": "",
                    "coco_url": "",
                    "date_captured": ""
                }
                coco_data["images"].append(image_info)

                # Add annotations
                for instance in data["detection"]["instances"]:
                    bbox = instance["bbox"]  # [x, y, w, h] format
                    # Convert to COCO format: [x, y, width, height]
                    x, y, x2, y2 = bbox
                    width = x2 - x
                    height = y2 - y

                    annotation = {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": instance["label"] + 1,  # Convert to 1-based indexing
                        "bbox": [x, y, width, height],
                        "area": width * height,
                        "iscrowd": 0,
                        "segmentation": []
                    }
                    coco_data["annotations"].append(annotation)
                    annotation_id += 1

                image_id += 1

    # Write COCO format file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, indent=2, ensure_ascii=False)

    print(f"Converted {len(coco_data['images'])} images and {len(coco_data['annotations'])} annotations")
    print(f"Output saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Convert JSONL to COCO format')
    parser.add_argument('--input', required=True, help='Input JSONL file')
    parser.add_argument('--output', required=True, help='Output COCO JSON file')
    parser.add_argument('--categories', required=True, help='Categories JSON file')

    args = parser.parse_args()

    # Load categories
    with open(args.categories, 'r', encoding='utf-8') as f:
        categories_data = json.load(f)
        categories = [cat["name"] for cat in categories_data["categories"]]

    convert_jsonl_to_coco(args.input, args.output, categories)


if __name__ == "__main__":
    # Stanford Cars categories (196 classes)
    categories = [
        'AM General Hummer SUV',
        'Acura Integra Type R',
        'Acura RL Sedan',
        'Acura TL Sedan',
        'Acura TL Type-S',
        'Acura TSX Sedan',
        'Acura ZDX Hatchback',
        'Aston Martin V8 Vantage Convertible',
        'Aston Martin V8 Vantage Coupe',
        'Aston Martin Virage Convertible',
        'Aston Martin Virage Coupe',
        'Audi 100 Sedan',
        'Audi 100 Wagon',
        'Audi A5 Coupe',
        'Audi R8 Coupe',
        'Audi RS 4 Convertible',
        'Audi S4 Sedan',
        'Audi S5 Convertible',
        'Audi S5 Coupe',
        'Audi S6 Sedan',
        'Audi TT Hatchback',
        'Audi TT RS Coupe',
        'Audi TTS Coupe',
        'Audi V8 Sedan',
        'BMW 1 Series Convertible',
        'BMW 1 Series Coupe',
        'BMW 3 Series Sedan',
        'BMW 3 Series Wagon',
        'BMW 6 Series Convertible',
        'BMW ActiveHybrid 5 Sedan',
        'BMW M3 Coupe',
        'BMW M5 Sedan',
        'BMW M6 Convertible',
        'BMW X3 SUV',
        'BMW X5 SUV',
        'BMW X6 SUV',
        'BMW Z4 Convertible',
        'Bentley Arnage Sedan',
        'Bentley Continental Flying Spur Sedan',
        'Bentley Continental GT Coupe',
        'Bentley Continental Supersports Conv. Convertible',
        'Bentley Mulsanne Sedan',
        'Bugatti Veyron 16.4 Convertible',
        'Bugatti Veyron 16.4 Coupe',
        'Buick Enclave SUV',
        'Buick Rainier SUV',
        'Buick Regal GS',
        'Buick Verano Sedan',
        'Cadillac CTS-V Sedan',
        'Cadillac Escalade EXT Crew Cab',
        'Cadillac SRX SUV',
        'Chevrolet Avalanche Crew Cab',
        'Chevrolet Camaro Convertible',
        'Chevrolet Cobalt SS',
        'Chevrolet Corvette Convertible',
        'Chevrolet Corvette Ron Fellows Edition Z06',
        'Chevrolet Corvette ZR1',
        'Chevrolet Express Cargo Van',
        'Chevrolet Express Van',
        'Chevrolet HHR SS',
        'Chevrolet Impala Sedan',
        'Chevrolet Malibu Hybrid Sedan',
        'Chevrolet Malibu Sedan',
        'Chevrolet Monte Carlo Coupe',
        'Chevrolet Silverado 1500 Classic Extended Cab',
        'Chevrolet Silverado 1500 Extended Cab',
        'Chevrolet Silverado 1500 Hybrid Crew Cab',
        'Chevrolet Silverado 1500 Regular Cab',
        'Chevrolet Silverado 2500HD Regular Cab',
        'Chevrolet Sonic Sedan',
        'Chevrolet Tahoe Hybrid SUV',
        'Chevrolet TrailBlazer SS',
        'Chevrolet Traverse SUV',
        'Chrysler 300 SRT-8',
        'Chrysler Aspen SUV',
        'Chrysler Crossfire Convertible',
        'Chrysler PT Cruiser Convertible',
        'Chrysler Sebring Convertible',
        'Chrysler Town and Country Minivan',
        'Daewoo Nubira Wagon',
        'Dodge Caliber Wagon',
        'Dodge Caravan Minivan',
        'Dodge Challenger SRT8',
        'Dodge Charger SRT-8',
        'Dodge Charger Sedan',
        'Dodge Dakota Club Cab',
        'Dodge Dakota Crew Cab',
        'Dodge Durango SUV',
        'Dodge Journey SUV',
        'Dodge Magnum Wagon',
        'Dodge Ram Pickup 3500 Crew Cab',
        'Dodge Ram Pickup 3500 Quad Cab',
        'Dodge Sprinter Cargo Van',
        'Eagle Talon Hatchback',
        'FIAT 500 Abarth',
        'FIAT 500 Convertible',
        'Ferrari 458 Italia Convertible',
        'Ferrari 458 Italia Coupe',
        'Ferrari California Convertible',
        'Ferrari FF Coupe',
        'Fisker Karma Sedan',
        'Ford E-Series Wagon Van',
        'Ford Edge SUV',
        'Ford Expedition EL SUV',
        'Ford F-150 Regular Cab',
        'Ford F-450 Super Duty Crew Cab',
        'Ford Fiesta Sedan',
        'Ford Focus Sedan',
        'Ford Freestar Minivan',
        'Ford GT Coupe',
        'Ford Mustang Convertible',
        'Ford Ranger SuperCab',
        'GMC Acadia SUV',
        'GMC Canyon Extended Cab',
        'GMC Savana Van',
        'GMC Terrain SUV',
        'GMC Yukon Hybrid SUV',
        'Geo Metro Convertible',
        'HUMMER H2 SUT Crew Cab',
        'HUMMER H3T Crew Cab',
        'Honda Accord Coupe',
        'Honda Accord Sedan',
        'Honda Odyssey Minivan',
        'Hyundai Accent Sedan',
        'Hyundai Azera Sedan',
        'Hyundai Elantra Sedan',
        'Hyundai Elantra Touring Hatchback',
        'Hyundai Genesis Sedan',
        'Hyundai Santa Fe SUV',
        'Hyundai Sonata Hybrid Sedan',
        'Hyundai Sonata Sedan',
        'Hyundai Tucson SUV',
        'Hyundai Veloster Hatchback',
        'Hyundai Veracruz SUV',
        'Infiniti G Coupe IPL',
        'Infiniti QX56 SUV',
        'Isuzu Ascender SUV',
        'Jaguar XK XKR',
        'Jeep Compass SUV',
        'Jeep Grand Cherokee SUV',
        'Jeep Liberty SUV',
        'Jeep Patriot SUV',
        'Jeep Wrangler SUV',
        'Lamborghini Aventador Coupe',
        'Lamborghini Diablo Coupe',
        'Lamborghini Gallardo LP 570-4 Superleggera',
        'Lamborghini Reventon Coupe',
        'Land Rover LR2 SUV',
        'Land Rover Range Rover SUV',
        'Lincoln Town Car Sedan',
        'MINI Cooper Roadster Convertible',
        'Maybach Landaulet Convertible',
        'Mazda Tribute SUV',
        'McLaren MP4-12C Coupe',
        'Mercedes-Benz 300-Class Convertible',
        'Mercedes-Benz C-Class Sedan',
        'Mercedes-Benz E-Class Sedan',
        'Mercedes-Benz S-Class Sedan',
        'Mercedes-Benz SL-Class Coupe',
        'Mercedes-Benz Sprinter Van',
        'Mitsubishi Lancer Sedan',
        'Nissan 240SX Coupe',
        'Nissan Juke Hatchback',
        'Nissan Leaf Hatchback',
        'Nissan NV Passenger Van',
        'Plymouth Neon Coupe',
        'Porsche Panamera Sedan',
        'Ram C/V Cargo Van Minivan',
        'Rolls-Royce Ghost Sedan',
        'Rolls-Royce Phantom Drophead Coupe Convertible',
        'Rolls-Royce Phantom Sedan',
        'Scion xD Hatchback',
        'Spyker C8 Convertible',
        'Spyker C8 Coupe',
        'Suzuki Aerio Sedan',
        'Suzuki Kizashi Sedan',
        'Suzuki SX4 Hatchbook',
        'Suzuki SX4 Sedan',
        'Tesla Model S Sedan',
        'Toyota 4Runner SUV',
        'Toyota Camry Sedan',
        'Toyota Corolla Sedan',
        'Toyota Sequoia SUV',
        'Volkswagen Beetle Hatchback',
        'Volkswagen Golf Hatchback',
        'Volvo 240 Sedan',
        'Volvo C30 Hatchback',
        'Volvo XC90 SUV',
        'smart fortwo Convertible'
    ]

    import sys
    if len(sys.argv) > 1:
        main()
    else:
        # Default conversion for Stanford Cars dataset
        data_root = "/home/david/mmdetection/data/StanfordCar/annotations/"

        files_to_convert = [
            ("train189Modellabel_OD.json", "train189Modellabel_OD_coco.json"),
            ("val189Modellabel_OD.json", "val189Modellabel_OD_coco.json"),
            ("test189Modelabel_OD.json", "test189Modelabel_OD_coco.json")
        ]

        for input_file, output_file in files_to_convert:
            input_path = data_root + input_file
            output_path = data_root + output_file

            try:
                print(f"Converting {input_file}...")
                convert_jsonl_to_coco(input_path, output_path, categories)
                print(f"✓ Converted {input_file} to {output_file}")
                print()
            except FileNotFoundError:
                print(f"⚠ File not found: {input_file}")
            except Exception as e:
                print(f"✗ Error converting {input_file}: {e}")