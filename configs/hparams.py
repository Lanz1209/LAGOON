def get_hparams_class(dataset_name):
    """Return the algorithm class with the given name."""
    if dataset_name not in globals():
        raise NotImplementedError("Dataset not found: {}".format(dataset_name))
    return globals()[dataset_name]


class HAR():
    def __init__(self):
        super(HAR, self).__init__()
        self.train_params = {
                'num_epochs': 100,
                'batch_size': 32,
                'weight_decay': 1e-4,
                'step_size': 50,
                'lr_decay': 0.5
        }

        self.alg_hparams = {
            'CoTMix': {
                'learning_rate': 0.001,
                'mix_ratio': 0.9,
                'temporal_shift': 14,
                'src_cls_weight': 0.78,
                'src_supCon_weight': 0.1,
                'trg_cont_weight': 0.1,
                'trg_entropy_weight': 0.05,
            },
            'LAGOON': {
                'learning_rate': 0.0013,
                'mix_ratio': 0.5759,
                'src_cls_weight': 0.53148,
                'src_supCon_weight': 0.91572,
                'trg_cont_weight': 0.13843,
                'trg_entropy_weight': 0.13137,
                'ema_alpha': 0.999,
                'pseudo_thr': 0.5703,
                'ramp_center': 10,
                'ramp_slope': 7,
                'lca_weight_max': 1,
                'soft_temp': 1.72,
                'tra_lags': 8,
            },
        }


class EEG():
    def __init__(self):
        super(EEG, self).__init__()
        self.train_params = {
                'num_epochs': 100,
                'batch_size': 32,
                'weight_decay': 1e-4,
        }

        self.alg_hparams = {
            'CoTMix': {
                'learning_rate': 0.001,
                'mix_ratio': 0.79,
                'temporal_shift': 300,
                'src_cls_weight': 0.96,
                'src_supCon_weight': 0.1,
                'trg_cont_weight': 0.1,
                'trg_entropy_weight': 0.05,

            },
            'LAGOON': {
                'learning_rate': 0.00391,
                'mix_ratio': 0.80,
                'src_cls_weight': 0.8368,
                'src_supCon_weight': 0.4197,
                'trg_cont_weight': 0.3144,
                'trg_entropy_weight': 0.2492,
                'ema_alpha': 0.995,
                'pseudo_thr': 0.6,
                'ramp_center': 10,
                'ramp_slope': 0.4235,
                'lca_weight_max': 0.5861,
                'soft_temp': 0.57,
                'tra_lags': 64,
            },

        }



class WISDM():
    def __init__(self):
        super(WISDM, self).__init__()
        self.train_params = {
                'num_epochs': 100,
                'batch_size': 32,
                'weight_decay': 0.0001,

        }

        self.input_channels = 3
        self.enc_in = self.input_channels

        self.alg_hparams = {
            'CoTMix': {
                'learning_rate': 0.001,
                'mix_ratio': 0.62,
                'temporal_shift': 16,
                'src_cls_weight': 0.999,
                'src_supCon_weight': 0.17,
                'trg_cont_weight': 0.15,
                'trg_entropy_weight': 0.078,
            },
            'LAGOON': {
                'learning_rate': 0.0027,
                'mix_ratio': 0.61,
                'src_cls_weight': 0.98,
                'src_supCon_weight': 0.39,
                'trg_cont_weight': 0.27,
                'trg_entropy_weight': 0.12,
                'ema_alpha': 0.91,
                'pseudo_thr': 0.1,
                'ramp_center': 50,
                'ramp_slope': 4,
                'lca_weight_max': 0.10,
                'soft_temp': 0.75,
                'tra_lags': 9,
            },

        }


class HHAR():
    def __init__(self):
        super(HHAR, self).__init__()
        self.train_params = {
                'num_epochs': 100,
                'batch_size': 32,
                'weight_decay': 1e-4,

        }

        self.alg_hparams = {
            'CoTMix': {
                'learning_rate': 0.0003,
                'mix_ratio': 0.4133,
                'temporal_shift': 12,
                'src_cls_weight': 0.6581,
                'src_supCon_weight': 0.061,
                'trg_cont_weight': 0.1417,
                'trg_entropy_weight': 0.0545,

            },
           'LAGOON': {
                'learning_rate': 0.00097,
                'mix_ratio': 0.35,
                'src_cls_weight': 0.83,
                'src_supCon_weight': 0.39,
                'trg_cont_weight': 0.28,
                'trg_entropy_weight': 0.19,
                'ema_alpha': 0.9963,
                'pseudo_thr': 0.5,
                'ramp_center': 40,
                'ramp_slope': 5.61,
                'lca_weight_max': 0.4,
                'soft_temp': 0.26,
                'tra_lags': 7,
            }

        }





