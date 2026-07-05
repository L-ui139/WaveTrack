from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.

    settings.davis_dir = ''
    settings.got10k_lmdb_path = '/root/shared-nvme/dataset/got10k_lmdb'
    settings.got10k_path = '/root/shared-nvme/dataset/got10k'
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.itb_path = '/root/shared-nvme/dataset/itb'
    settings.lasot_extension_subset_path_path = '/root/shared-nvme/dataset/lasot_extension_subset'
    settings.lasot_lmdb_path = '/root/shared-nvme/dataset/lasot_lmdb'
    settings.lasot_path = '/root/shared-nvme/dataset/lasot'
    settings.network_path = '/root/miniconda3/code/CADTrack-main/output/test/networks'    # Where tracking networks are stored.
    settings.nfs_path = '/root/shared-nvme/dataset/nfs'
    settings.otb_path = '/root/shared-nvme/dataset/otb'
    settings.prj_dir = '/root/miniconda3/code/CADTrack-main'
    settings.result_plot_path = '/root/miniconda3/code/CADTrack-main/output/test/result_plots'
    settings.results_path = '/root/miniconda3/code/CADTrack-main/output/test/tracking_results'    # Where to store tracking results
    settings.save_dir = '/root/miniconda3/code/CADTrack-main/output'
    settings.segmentation_path = '/root/miniconda3/code/CADTrack-main/output/test/segmentation_results'
    settings.tc128_path = '/root/shared-nvme/dataset/TC128'
    settings.tn_packed_results_path = ''
    settings.tnl2k_path = '/root/shared-nvme/dataset/tnl2k'
    settings.tpl_path = ''
    settings.trackingnet_path = '/root/shared-nvme/dataset/trackingnet'
    settings.uav_path = '/root/shared-nvme/dataset/uav'
    settings.vot18_path = '/root/shared-nvme/dataset/vot2018'
    settings.vot22_path = '/root/shared-nvme/dataset/vot2022'
    settings.vot_path = '/root/shared-nvme/dataset/VOT2019'
    settings.youtubevos_dir = ''

    return settings

