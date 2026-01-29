# GroundingCLIP with CLIP-large Configuration for Stanford Cars Model Dataset
# ===========================================================================
# Scratch training on Stanford Cars (189 car models) using GroundingCLIP architecture
# - CLIP-large text encoder (768-dim, pretrained)
# - Swin-Tiny backbone (ImageNet pretrained)
# - Sentence-level independent class processing
# - 50 epochs, batch_size=4 per GPU
# ===========================================================================

_base_ = './swin-t_clip-large_scratch_1x_coco.py'

# Dataset configuration
data_root = 'data/StanfordCar/'

# Class names - 189 car models (MUST match label_map order)
class_name = (
    'AM General Hummer SUV', 'Acura Integra Type R', 'Acura RL Sedan', 'Acura TL Sedan',
    'Acura TL Type-S', 'Acura TSX Sedan', 'Acura ZDX Hatchback', 'Aston Martin V8 Vantage Convertible',
    'Aston Martin V8 Vantage Coupe', 'Aston Martin Virage Convertible', 'Aston Martin Virage Coupe',
    'Audi 100 Sedan', 'Audi 100 Wagon', 'Audi A5 Coupe', 'Audi R8 Coupe', 'Audi RS 4 Convertible',
    'Audi S4 Sedan', 'Audi S5 Convertible', 'Audi S5 Coupe', 'Audi S6 Sedan', 'Audi TT Hatchback',
    'Audi TT RS Coupe', 'Audi TTS Coupe', 'Audi V8 Sedan', 'BMW 1 Series Convertible',
    'BMW 1 Series Coupe', 'BMW 3 Series Sedan', 'BMW 3 Series Wagon', 'BMW 6 Series Convertible',
    'BMW ActiveHybrid 5 Sedan', 'BMW M3 Coupe', 'BMW M5 Sedan', 'BMW M6 Convertible', 'BMW X3 SUV',
    'BMW X5 SUV', 'BMW X6 SUV', 'BMW Z4 Convertible', 'Bentley Arnage Sedan',
    'Bentley Continental Flying Spur Sedan', 'Bentley Continental GT Coupe',
    'Bentley Continental Supersports Conv. Convertible', 'Bentley Mulsanne Sedan',
    'Bugatti Veyron 16.4 Convertible', 'Bugatti Veyron 16.4 Coupe', 'Buick Enclave SUV',
    'Buick Rainier SUV', 'Buick Regal GS', 'Buick Verano Sedan', 'Cadillac CTS-V Sedan',
    'Cadillac Escalade EXT Crew Cab', 'Cadillac SRX SUV', 'Chevrolet Avalanche Crew Cab',
    'Chevrolet Camaro Convertible', 'Chevrolet Cobalt SS', 'Chevrolet Corvette Convertible',
    'Chevrolet Corvette Ron Fellows Edition Z06', 'Chevrolet Corvette ZR1', 'Chevrolet Express Cargo Van',
    'Chevrolet Express Van', 'Chevrolet HHR SS', 'Chevrolet Impala Sedan',
    'Chevrolet Malibu Hybrid Sedan', 'Chevrolet Malibu Sedan', 'Chevrolet Monte Carlo Coupe',
    'Chevrolet Silverado 1500 Classic Extended Cab', 'Chevrolet Silverado 1500 Extended Cab',
    'Chevrolet Silverado 1500 Hybrid Crew Cab', 'Chevrolet Silverado 1500 Regular Cab',
    'Chevrolet Silverado 2500HD Regular Cab', 'Chevrolet Sonic Sedan', 'Chevrolet Tahoe Hybrid SUV',
    'Chevrolet TrailBlazer SS', 'Chevrolet Traverse SUV', 'Chrysler 300 SRT-8', 'Chrysler Aspen SUV',
    'Chrysler Crossfire Convertible', 'Chrysler PT Cruiser Convertible', 'Chrysler Sebring Convertible',
    'Chrysler Town and Country Minivan', 'Daewoo Nubira Wagon', 'Dodge Caliber Wagon',
    'Dodge Caravan Minivan', 'Dodge Challenger SRT8', 'Dodge Charger SRT-8', 'Dodge Charger Sedan',
    'Dodge Dakota Club Cab', 'Dodge Dakota Crew Cab', 'Dodge Durango SUV', 'Dodge Journey SUV',
    'Dodge Magnum Wagon', 'Dodge Ram Pickup 3500 Crew Cab', 'Dodge Ram Pickup 3500 Quad Cab',
    'Dodge Sprinter Cargo Van', 'Eagle Talon Hatchback', 'FIAT 500 Abarth', 'FIAT 500 Convertible',
    'Ferrari 458 Italia Convertible', 'Ferrari 458 Italia Coupe', 'Ferrari California Convertible',
    'Ferrari FF Coupe', 'Fisker Karma Sedan', 'Ford E-Series Wagon Van', 'Ford Edge SUV',
    'Ford Expedition EL SUV', 'Ford F-150 Regular Cab', 'Ford F-450 Super Duty Crew Cab',
    'Ford Fiesta Sedan', 'Ford Focus Sedan', 'Ford Freestar Minivan', 'Ford GT Coupe',
    'Ford Mustang Convertible', 'Ford Ranger SuperCab', 'GMC Acadia SUV', 'GMC Canyon Extended Cab',
    'GMC Savana Van', 'GMC Terrain SUV', 'GMC Yukon Hybrid SUV', 'Geo Metro Convertible',
    'HUMMER H2 SUT Crew Cab', 'HUMMER H3T Crew Cab', 'Honda Accord Coupe', 'Honda Accord Sedan',
    'Honda Odyssey Minivan', 'Hyundai Accent Sedan', 'Hyundai Azera Sedan', 'Hyundai Elantra Sedan',
    'Hyundai Elantra Touring Hatchback', 'Hyundai Genesis Sedan', 'Hyundai Santa Fe SUV',
    'Hyundai Sonata Hybrid Sedan', 'Hyundai Sonata Sedan', 'Hyundai Tucson SUV',
    'Hyundai Veloster Hatchback', 'Hyundai Veracruz SUV', 'Infiniti G Coupe IPL', 'Infiniti QX56 SUV',
    'Isuzu Ascender SUV', 'Jaguar XK XKR', 'Jeep Compass SUV', 'Jeep Grand Cherokee SUV',
    'Jeep Liberty SUV', 'Jeep Patriot SUV', 'Jeep Wrangler SUV', 'Lamborghini Aventador Coupe',
    'Lamborghini Diablo Coupe', 'Lamborghini Gallardo LP 570-4 Superleggera', 'Lamborghini Reventon Coupe',
    'Land Rover LR2 SUV', 'Land Rover Range Rover SUV', 'Lincoln Town Car Sedan',
    'MINI Cooper Roadster Convertible', 'Maybach Landaulet Convertible', 'Mazda Tribute SUV',
    'McLaren MP4-12C Coupe', 'Mercedes-Benz 300-Class Convertible', 'Mercedes-Benz C-Class Sedan',
    'Mercedes-Benz E-Class Sedan', 'Mercedes-Benz S-Class Sedan', 'Mercedes-Benz SL-Class Coupe',
    'Mercedes-Benz Sprinter Van', 'Mitsubishi Lancer Sedan', 'Nissan 240SX Coupe',
    'Nissan Juke Hatchback', 'Nissan Leaf Hatchback', 'Nissan NV Passenger Van', 'Plymouth Neon Coupe',
    'Porsche Panamera Sedan', 'Ram C/V Cargo Van Minivan', 'Rolls-Royce Ghost Sedan',
    'Rolls-Royce Phantom Drophead Coupe Convertible', 'Rolls-Royce Phantom Sedan', 'Scion xD Hatchback',
    'Spyker C8 Convertible', 'Spyker C8 Coupe', 'Suzuki Aerio Sedan', 'Suzuki Kizashi Sedan',
    'Suzuki SX4 Hatchback', 'Suzuki SX4 Sedan', 'Tesla Model S Sedan', 'Toyota 4Runner SUV',
    'Toyota Camry Sedan', 'Toyota Corolla Sedan', 'Toyota Sequoia SUV', 'Volkswagen Beetle Hatchback',
    'Volkswagen Golf Hatchback', 'Volvo 240 Sedan', 'Volvo C30 Hatchback', 'Volvo XC90 SUV',
    'smart fortwo Convertible'
)
num_classes = len(class_name)  # 189 classes

# Generate color palette for visualization (cycle through colors)
base_colors = [
    (220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228),
    (0, 60, 100), (0, 80, 100), (0, 0, 70), (0, 0, 192), (250, 170, 30),
    (100, 170, 30), (220, 220, 0), (175, 116, 175), (250, 0, 30), (165, 42, 42),
    (255, 77, 255), (0, 226, 252), (182, 182, 255), (0, 82, 0), (120, 166, 157)
]
palette = (base_colors * 10)[:num_classes]  # Extend palette to cover all classes

metainfo = dict(classes=class_name, palette=palette)

# Model: update num_classes
model = dict(bbox_head=dict(num_classes=num_classes))

# Train dataloader
train_dataloader = dict(
    batch_size=8,  # Optimized for RTX 4090 (2x from default)
    num_workers=4,  # Adequate workers for data loading
    persistent_workers=True,  # Keep workers alive between epochs
    pin_memory=True,  # Faster CPU->GPU transfer
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/train189Modellabel.json',
        data_prefix=dict(img='images/cars_trainval/')))

# Val dataloader
val_dataloader = dict(
    batch_size=8,  # Optimized for RTX 4090 (2x from default)
    num_workers=4,  # Adequate workers for data loading
    persistent_workers=True,  # Keep workers alive between epochs
    pin_memory=True,  # Faster CPU->GPU transfer
    dataset=dict(
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/val189Modellabel.json',
        data_prefix=dict(img='images/cars_trainval/')))

test_dataloader = val_dataloader

# Evaluators with classwise metrics
val_evaluator = dict(
    ann_file=data_root + 'annotations/val189Modellabel.json',
    classwise=True)
test_evaluator = val_evaluator

# Training schedule (50 epochs)
max_epochs = 50

# Checkpoint and logging configuration
default_hooks = dict(
    checkpoint=dict(interval=5, max_keep_ckpts=2, save_best='coco/bbox_mAP'),
    logger=dict(type='LoggerHook', interval=50),
    visualization=dict(type='DetVisualizationHook', draw=True))

train_cfg = dict(max_epochs=max_epochs, val_interval=5)

# Learning rate schedule (decay at 70% and 90% of training)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=30),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[35, 45],  # 70% (35/50) and 90% (45/50) of training
        gamma=0.1)
]

# Optimizer with reduced learning rates for pretrained components
optim_wrapper = dict(
    optimizer=dict(lr=0.0001),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.1),
        }))

# Weights & Biases logging configuration
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip-stanfordcar',
            name='groundingclip-large-scratch-model-50e',
            config=dict(
                architecture='GroundingCLIP',
                model_type='GroundingDINOIndependent',
                backbone='swin-tiny',
                language_model='clip-large-patch14',
                text_encoder_dim=768,
                processing='sentence-level-independent',
                pretrained_backbone=True,
                pretrained_language_model=True,
                training_mode='scratch',
                dataset='stanford-car-model',
                num_classes=num_classes,
                batch_size=4,
                base_learning_rate=0.0001,
                backbone_lr_mult=0.1,
                language_model_lr_mult=0.1,
                max_epochs=max_epochs,
                lr_decay_milestones=[35, 45],
                warmup_iterations=30,
                gradient_checkpointing=True,
                prompt_template='a photo of a {}',
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')
