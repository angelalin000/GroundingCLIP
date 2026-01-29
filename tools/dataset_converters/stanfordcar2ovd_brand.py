import argparse
import json
import os.path

# Base classes: common car brands (seen during training)
base_brands = (
    'AM General', 'Acura', 'Audi', 'BMW', 'Buick', 'Cadillac', 'Chevrolet',
    'Chrysler', 'Daewoo', 'Dodge', 'Eagle', 'FIAT', 'Ford', 'GMC', 'Geo',
    'HUMMER', 'Honda', 'Hyundai', 'Infiniti', 'Isuzu', 'Jaguar', 'Jeep',
    'Kia', 'Land Rover', 'Lincoln', 'MINI', 'Mazda', 'Mercedes-Benz',
    'Mitsubishi', 'Nissan', 'Plymouth', 'Porsche', 'Ram', 'Scion', 'Suzuki',
    'Tesla', 'Toyota', 'Volkswagen', 'Volvo', 'smart'
)

# Novel classes: luxury/rare car brands (unseen during training, for OVD evaluation)
novel_brands = (
    'Ferrari', 'Lamborghini', 'Bugatti', 'Rolls-Royce', 'Aston Martin',
    'McLaren', 'Bentley', 'Maybach', 'Spyker', 'Fisker'
)


def filter_annotation(anno_dict, split_name_list, class_id_to_split):
    """Filter annotations based on split names.

    Args:
        anno_dict (dict): COCO format annotation dictionary
        split_name_list (list): List of split names to keep (e.g., ['seen'] or ['seen', 'unseen'])
        class_id_to_split (dict): Mapping from category_id to split name
    """
    filtered_categories = []
    for item in anno_dict['categories']:
        if class_id_to_split.get(item['id']) in split_name_list:
            item['split'] = class_id_to_split.get(item['id'])
            filtered_categories.append(item)
    anno_dict['categories'] = filtered_categories

    filtered_images = []
    filtered_annotations = []
    useful_image_ids = set()
    for item in anno_dict['annotations']:
        if class_id_to_split.get(item['category_id']) in split_name_list:
            filtered_annotations.append(item)
            useful_image_ids.add(item['image_id'])
    for item in anno_dict['images']:
        if item['id'] in useful_image_ids:
            filtered_images.append(item)
    anno_dict['annotations'] = filtered_annotations
    anno_dict['images'] = filtered_images


def coco2ovd(args):
    """Convert Stanford Car 50 brand dataset to OVD format.

    Args:
        args: Command line arguments containing data_root
    """
    ann_path = os.path.join(args.data_root, 'annotations/')

    # Load training annotations
    with open(ann_path + 'train29Brandlabel.json', 'r') as fin:
        coco_train_anno_all = json.load(fin)

    # Create mapping from category ID to split (seen/unseen)
    class_id_to_split = {}
    for item in coco_train_anno_all['categories']:
        if item['name'] in base_brands:
            class_id_to_split[item['id']] = 'seen'
        elif item['name'] in novel_brands:
            class_id_to_split[item['id']] = 'unseen'

    # Filter training set to only include base (seen) classes
    filter_annotation(coco_train_anno_all, ['seen'], class_id_to_split)
    output_train_path = ann_path + 'train29Brandlabel_seen.json'
    with open(output_train_path, 'w') as fout:
        json.dump(coco_train_anno_all, fout)
    print(f'Training set (seen classes only) saved to: {output_train_path}')
    print(f'  - Categories: {len(coco_train_anno_all["categories"])}')
    print(f'  - Images: {len(coco_train_anno_all["images"])}')
    print(f'  - Annotations: {len(coco_train_anno_all["annotations"])}')

    # Load validation annotations
    with open(ann_path + 'val29Brandlabel.json', 'r') as fin:
        coco_val_anno_all = json.load(fin)

    # Filter validation set to include all classes (both seen and unseen)
    filter_annotation(coco_val_anno_all, ['seen', 'unseen'], class_id_to_split)
    output_val_path = ann_path + 'val29Brandlabel_all.json'
    with open(output_val_path, 'w') as fout:
        json.dump(coco_val_anno_all, fout)
    print(f'\nValidation set (all classes) saved to: {output_val_path}')
    print(f'  - Categories: {len(coco_val_anno_all["categories"])}')
    print(f'  - Images: {len(coco_val_anno_all["images"])}')
    print(f'  - Annotations: {len(coco_val_anno_all["annotations"])}')

    # Print split statistics
    seen_categories = [cat for cat in coco_val_anno_all['categories'] if cat.get('split') == 'seen']
    unseen_categories = [cat for cat in coco_val_anno_all['categories'] if cat.get('split') == 'unseen']
    print(f'\nSplit statistics:')
    print(f'  - Seen (base) classes: {len(seen_categories)}')
    print(f'  - Unseen (novel) classes: {len(unseen_categories)}')

    if len(seen_categories) > 0:
        print(f'\nSeen brands: {sorted([cat["name"] for cat in seen_categories])}')
    if len(unseen_categories) > 0:
        print(f'\nUnseen brands: {sorted([cat["name"] for cat in unseen_categories])}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Stanford Car 50 brand to OVD format converter.', add_help=True)
    parser.add_argument('data_root', type=str, help='Stanford Car dataset root path')
    args = parser.parse_args()

    coco2ovd(args)
