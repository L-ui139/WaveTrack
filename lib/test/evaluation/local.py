from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.

    settings.davis_dir = ''
    settings.got10k_lmdb_path = '/clzs_test022/dataset/rbgt_tracking/got10k_lmdb'
    settings.got10k_path = '/clzs_test022/dataset/rbgt_tracking/got10k'
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.itb_path = '/clzs_test022/dataset/rbgt_tracking/itb'
    settings.lasot_extension_subset_path_path = '/clzs_test022/dataset/rbgt_tracking/lasot_extension_subset'
    settings.lasot_lmdb_path = '/clzs_test022/dataset/rbgt_tracking/lasot_lmdb'
    settings.lasot_path = '/clzs_test022/dataset/rbgt_tracking/lasot'
    settings.network_path = '/clzs_test022/lj/CADTrack-main/output/test/networks'    # Where tracking networks are stored.
    settings.nfs_path = '/clzs_test022/dataset/rbgt_tracking/nfs'
    settings.otb_path = '/clzs_test022/dataset/rbgt_tracking/otb'
    settings.prj_dir = '/clzs_test022/lj/CADTrack-main'
    settings.result_plot_path = '/clzs_test022/lj/CADTrack-main/output/test/result_plots'
    settings.results_path = '/clzs_test022/lj/CADTrack-main/output/test/tracking_results'    # Where to store tracking results
    settings.save_dir = '/clzs_test022/lj/CADTrack-main/output'
    settings.segmentation_path = '/clzs_test022/lj/CADTrack-main/output/test/segmentation_results'
    settings.tc128_path = '/clzs_test022/dataset/rbgt_tracking/TC128'
    settings.tn_packed_results_path = ''
    settings.tnl2k_path = '/clzs_test022/dataset/rbgt_tracking/tnl2k'
    settings.tpl_path = ''
    settings.trackingnet_path = '/clzs_test022/dataset/rbgt_tracking/trackingnet'
    settings.uav_path = '/clzs_test022/dataset/rbgt_tracking/uav'
    settings.vot18_path = '/clzs_test022/dataset/rbgt_tracking/vot2018'
    settings.vot22_path = '/clzs_test022/dataset/rbgt_tracking/vot2022'
    settings.vot_path = '/clzs_test022/dataset/rbgt_tracking/VOT2019'
    settings.youtubevos_dir = ''

    return settings

