sweep_train_hparams = {}

sweep_alg_hparams = {
        'LAGOON': {
            'learning_rate':            {'values': [5e-3, 3e-3, 1e-3, 7e-3]},
            'src_cls_weight':           {'distribution': 'uniform', 'min': 1e-1, 'max': 1},
            'mix_ratio':                {'distribution': 'uniform', 'min': 0.1, 'max': 0.99},
            'src_supCon_weight':        {'distribution': 'uniform', 'min': 1e-3, 'max': 1},
            'trg_cont_weight':          {'distribution': 'uniform', 'min': 1e-3, 'max': 1},
            'trg_entropy_weight':       {'distribution': 'uniform', 'min': 1e-3, 'max': 1},
            'ema_alpha':                {'distribution': 'uniform', 'min': 1e-3, 'max': 1},
            'pseudo_thr':               {'distribution': 'uniform', 'min': 0.1, 'max': 1},
            'ramp_center':              {'values': [10, 20, 30, 40,50,60]},
            'ramp_slope':               {'distribution': 'uniform', 'min': 1, 'max': 10},
            'lca_weight_max':           {'distribution': 'uniform', 'min': 1e-3, 'max': 1},
            'soft_temp':                {'distribution': 'uniform', 'min': 0.25, 'max': 2.0},
            'tra_lags':                 {'values': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},
        }

}












