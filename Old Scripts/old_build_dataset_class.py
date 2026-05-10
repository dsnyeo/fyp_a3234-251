def build_dataset(is_train=True, test_mode=False, args=None):
    data_type=args.sfer_data_set
    print(f"using {data_type} dataset")
    if data_type=='affectnet-8':
        if is_train:
            return AffectDataset(
                data_path="AffectNetdataset/Manually_Annotated_Images",
                annotaion_path="data/AffectNetdataset/train_affectnet_2w.txt",
                transform=data_augment,
                is_train=is_train
            ), 8
        else:
            return AffectDataset(
                data_path="data/AffectNetdataset/Manually_Annotated_Images",
                annotaion_path="data/data/AffectNetdataset/test_affectnet7_2w.txt",
                transform=data_transforms_val,
                is_train=is_train
            ), 8
    elif data_type=='affectnet-7':
        if is_train:
            return AffectDataset(
                data_path="data/AffectNetdataset/Manually_Annotated_Images",
                annotaion_path="data/AffectNetdataset/train_affectnet7_2w.txt",
                transform=data_augment,
                is_train=True
            ), 7
        else:
            return AffectDataset(
                data_path="data/AffectNetdataset/Manually_Annotated_Images",
                annotaion_path="data/AffectNetdataset/test_affectnet7_2w.txt",
                transform=data_transforms_val,
                is_train=False
            ), 7
    else:
        print('Not support yet')