class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = '/root/miniconda3/code/CADTrack-main'    # Base directory for saving network checkpoints.
        self.tensorboard_dir = '/root/miniconda3/code/CADTrack-main/tensorboard'    # Directory for tensorboard files.
        self.pretrained_networks = '/root/miniconda3/code/CADTrack-main/pretrained_networks'
        self.got10k_val_dir = '/root/shared-nvme/dataset/got10k/val'
        self.lasot_lmdb_dir = '/root/shared-nvme/dataset/lasot_lmdb'
        self.got10k_lmdb_dir = '/root/shared-nvme/dataset/got10k_lmdb'
        self.trackingnet_lmdb_dir = '/root/shared-nvme/dataset/trackingnet_lmdb'
        self.coco_lmdb_dir = '/root/shared-nvme/dataset/coco_lmdb'
        self.coco_dir = '/root/shared-nvme/dataset/coco'
        self.lasot_dir = '/root/shared-nvme/dataset/lasot'
        self.got10k_dir = '/root/shared-nvme/dataset/got10k/train'
        self.trackingnet_dir = '/root/shared-nvme/dataset/trackingnet'
        self.depthtrack_dir = '/root/shared-nvme/dataset/depthtrack/train'
        self.lasher_dir = '/root/shared-nvme/dataset/lasher/trainingset'
        self.visevent_dir = '/root/shared-nvme/dataset/visevent/train'
