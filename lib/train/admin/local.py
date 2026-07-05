class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = '/clzs_test022/lj/CADTrack-main'    # Base directory for saving network checkpoints.
        self.tensorboard_dir = '/clzs_test022/lj/CADTrack-main/tensorboard'    # Directory for tensorboard files.
        self.pretrained_networks = '/clzs_test022/lj/CADTrack-main/pretrained_networks'
        self.got10k_val_dir = '/clzs_test022/dataset/rbgt_tracking/got10k/val'
        self.lasot_lmdb_dir = '/clzs_test022/dataset/rbgt_tracking/lasot_lmdb'
        self.got10k_lmdb_dir = '/clzs_test022/dataset/rbgt_tracking/got10k_lmdb'
        self.trackingnet_lmdb_dir = '/clzs_test022/dataset/rbgt_tracking/trackingnet_lmdb'
        self.coco_lmdb_dir = '/clzs_test022/dataset/rbgt_tracking/coco_lmdb'
        self.coco_dir = '/clzs_test022/dataset/rbgt_tracking/coco'
        self.lasot_dir = '/clzs_test022/dataset/rbgt_tracking/lasot'
        self.got10k_dir = '/clzs_test022/dataset/rbgt_tracking/got10k/train'
        self.trackingnet_dir = '/clzs_test022/dataset/rbgt_tracking/trackingnet'
        self.depthtrack_dir = '/clzs_test022/dataset/rbgt_tracking/depthtrack/train'
        self.lasher_dir = '/clzs_test022/dataset/rbgt_tracking/lasher/trainingset'
        self.visevent_dir = '/clzs_test022/dataset/rbgt_tracking/visevent/train'
