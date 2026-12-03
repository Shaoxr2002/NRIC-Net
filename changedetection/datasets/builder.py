"""Official xBD loader contract; NRIC uses its compact instance-label adapter."""
from torch.utils.data import DataLoader
from .common import img_loader
from .damage_assessment import DamageAssessmentDataset

def build_loader(dataset, *, batch_size, shuffle, num_workers, **kwargs):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=False, **kwargs)

def build_dataset(dataset_name, *, dataset_path, data_list, crop_size,
                  max_iters=None, batch_size=1, split="train", suffix=".tif",
                  data_loader=img_loader):
    if dataset_name != "xBD":
        raise ValueError("This NRIC-Net release supports xBD building damage assessment.")
    return DamageAssessmentDataset(dataset_path=dataset_path, data_list=data_list,
        crop_size=crop_size, max_iters=max_iters, batch_size=batch_size,
        split=split, data_loader=data_loader)

def build_train_loader(args, **kwargs):
    dataset = build_dataset(args.dataset, dataset_path=args.train_dataset_path,
        data_list=args.train_data_name_list, crop_size=args.crop_size,
        max_iters=args.max_iters, batch_size=args.batch_size, split=args.type)
    return build_loader(dataset, batch_size=args.batch_size, shuffle=args.shuffle,
                        num_workers=6, **kwargs)

def build_eval_loader(dataset_name, *, dataset_path, data_list, crop_size,
                      split="test", batch_size=1, num_workers=4, suffix=".tif",
                      shuffle=False, **kwargs):
    dataset = build_dataset(dataset_name, dataset_path=dataset_path, data_list=data_list,
                            crop_size=crop_size, batch_size=batch_size, split=split)
    return build_loader(dataset, batch_size=batch_size, shuffle=shuffle,
                        num_workers=num_workers, **kwargs)

def make_data_loader(args, **kwargs):
    return build_train_loader(args, **kwargs)
