norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    type='EncoderDecoder',
    pretrained='open-mmlab://msra/hrnetv2_w48',
    backbone=dict(
        type='HRNetDual',
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=False,
        extra=dict(
            stage1=dict(
                num_modules=1,
                num_branches=1,
                block='BOTTLENECK',
                num_blocks=(4, ),
                num_channels=(64, )),
            stage2=dict(
                num_modules=1,
                num_branches=2,
                block='BASIC',
                num_blocks=(4, 4),
                num_channels=(48, 96)),
            stage3=dict(
                num_modules=4,
                num_branches=3,
                block='BASIC',
                num_blocks=(4, 4, 4),
                num_channels=(48, 96, 192)),
            stage4=dict(
                num_modules=3,
                num_branches=4,
                block='BASIC',
                num_blocks=(4, 4, 4, 4),
                num_channels=(48, 96, 192, 384))),
        traj_in_channels=4,
        traj_out_channels=64,
        mtr_regional_modes=('none', 'weak', 'normal', 'normal'),
        mtr_gamma_init=0.0,
        sprf_scales=(0, 1),
        sprf_num_regions=8,
        sprf_relation_channels=64),
    decode_head=dict(
        type='FCNHead',
        in_channels=[112, 160, 256, 448],
        in_index=(0, 1, 2, 3),
        channels=976,
        input_transform='resize_concat',
        kernel_size=1,
        num_convs=1,
        concat_input=False,
        dropout_ratio=-1,
        num_classes=3,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        loss_decode=[
            dict(
                type='TRSRFNetCrossEntropyLoss',
                class_weight=[0.05, 3.0, 1.0],
                loss_weight=1.0),
            dict(type='TRSRFNetDiceLoss', loss_weight=1.0)
        ],
        sampler=None),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
    auxiliary_head=[
        dict(
            type='FCNHead',
            in_channels=[160, 256, 448],
            channels=864,
            input_transform='resize_concat',
            in_index=(1, 2, 3),
            kernel_size=1,
            num_convs=1,
            norm_cfg=dict(type='BN', requires_grad=True),
            concat_input=False,
            dropout_ratio=-1,
            num_classes=3,
            align_corners=False,
            loss_decode=[
                dict(
                    type='TRSRFNetCrossEntropyLoss',
                    class_weight=[0.05, 3.0, 1.0],
                    loss_weight=0.4),
                dict(type='TRSRFNetDiceLoss', loss_weight=0.4)
            ]),
        dict(
            type='FCNHead',
            in_channels=[256, 448],
            channels=704,
            input_transform='resize_concat',
            in_index=(2, 3),
            kernel_size=1,
            num_convs=1,
            norm_cfg=dict(type='BN', requires_grad=True),
            concat_input=False,
            dropout_ratio=-1,
            num_classes=3,
            align_corners=False,
            loss_decode=[
                dict(
                    type='TRSRFNetCrossEntropyLoss',
                    class_weight=[0.05, 3.0, 1.0],
                    loss_weight=0.4),
                dict(type='TRSRFNetDiceLoss', loss_weight=0.4)
            ])
    ])
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0005)
optimizer_config = dict()
lr_config = dict(policy='poly', power=0.9, min_lr=0.0001, by_epoch=False)
runner = dict(type='IterBasedRunner', max_iters=1000)
checkpoint_config = dict(by_epoch=False, interval=1000, max_keep_ckpts=-1, save_last=True)
evaluation = dict(
    interval=200,
    metric=['mIoU', 'mDice'],
    pre_eval=True)
custom_imports = dict(
    imports=['mmseg.models.losses.trsrfnet_loss'],
    allow_failed_imports=False)
classes = ('background', 'free_green', 'free_hard')
palette = [[0, 0, 0], [0, 255, 0], [128, 64, 128]]
dataset_type = 'CustomDataset'
data_root = 'data'
img_norm_cfg = dict(
    mean=[62.14484866, 67.69474223, 65.19883835, 0.0, 0.0, 0.0, 0.0],
    std=[39.26080611, 38.97791043, 40.7339263, 1.0, 1.0, 1.0, 1.0],
    to_rgb=False)
crop_size = (512, 512)
train_pipeline = [
    dict(type='LoadNpyFromFile'),
    dict(type='LoadAnnotations'),
    dict(
        type='Resize',
        img_scale=(1024, 1024),
        multiscale_mode='range',
        ratio_range=(0.5, 2.0),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='Normalize',
        mean=[62.14484866, 67.69474223, 65.19883835, 0.0, 0.0, 0.0, 0.0],
        std=[39.26080611, 38.97791043, 40.7339263, 1.0, 1.0, 1.0, 1.0],
        to_rgb=False),
    dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg'])
]
test_pipeline = [
    dict(type='LoadNpyFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1024, 1024),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(
                type='Normalize',
                mean=[
                    62.14484866, 67.69474223, 65.19883835, 0.0, 0.0, 0.0, 0.0
                ],
                std=[39.26080611, 38.97791043, 40.7339263, 1.0, 1.0, 1.0, 1.0],
                to_rgb=False),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'])
        ])
]
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        type='CustomDataset',
        data_root='data',
        img_dir='images',
        ann_dir='masks',
        split='splits/train.txt',
        img_suffix='.npy',
        seg_map_suffix='.png',
        pipeline=[
            dict(type='LoadNpyFromFile'),
            dict(type='LoadAnnotations'),
            dict(
                type='Resize',
                img_scale=(1024, 1024),
                multiscale_mode='range',
                ratio_range=(0.5, 2.0),
                keep_ratio=True),
            dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
            dict(type='RandomFlip', prob=0.5),
            dict(
                type='Normalize',
                mean=[
                    62.14484866, 67.69474223, 65.19883835, 0.0, 0.0, 0.0, 0.0
                ],
                std=[39.26080611, 38.97791043, 40.7339263, 1.0, 1.0, 1.0, 1.0],
                to_rgb=False),
            dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_semantic_seg'])
        ],
        classes=('background', 'free_green', 'free_hard'),
        palette=[[0, 0, 0], [0, 255, 0], [128, 64, 128]]),
    val=dict(
        type='CustomDataset',
        data_root='data',
        img_dir='images',
        ann_dir='masks',
        split='splits/val.txt',
        img_suffix='.npy',
        seg_map_suffix='.png',
        pipeline=[
            dict(type='LoadNpyFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(1024, 1024),
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[
                            62.14484866, 67.69474223, 65.19883835, 0.0, 0.0,
                            0.0, 0.0
                        ],
                        std=[
                            39.26080611, 38.97791043, 40.7339263, 1.0, 1.0,
                            1.0, 1.0
                        ],
                        to_rgb=False),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ],
        classes=('background', 'free_green', 'free_hard'),
        palette=[[0, 0, 0], [0, 255, 0], [128, 64, 128]]),
    test=dict(
        type='CustomDataset',
        data_root='data',
        img_dir='images',
        ann_dir='masks',
        split='splits/test.txt',
        img_suffix='.npy',
        seg_map_suffix='.png',
        pipeline=[
            dict(type='LoadNpyFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(1024, 1024),
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[
                            62.14484866, 67.69474223, 65.19883835, 0.0, 0.0,
                            0.0, 0.0
                        ],
                        std=[
                            39.26080611, 38.97791043, 40.7339263, 1.0, 1.0,
                            1.0, 1.0
                        ],
                        to_rgb=False),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ],
        classes=('background', 'free_green', 'free_hard'),
        palette=[[0, 0, 0], [0, 255, 0], [128, 64, 128]]))
work_dir = './work_dirs/trsrfnet'
