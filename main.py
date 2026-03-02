import tensorflow.compat.v1 as tf

from tall.cluster.predictor import calculate_IoU
from tall.cluster.predictor import compute_IoU_recall_top_n_forreg
from tall.cluster.predictor import compute_ap
from tall.cluster.predictor import dense_to_one_hot
from tall.cluster.predictor import do_eval_slidingclips
from tall.cluster.predictor import nms_temporal
from tall.common.pickle_utils import load_pickle as _load_pickle
from tall.integration.deployment_manager import run_training

tf.disable_v2_behavior()


def main(_):
    run_training()


if __name__ == "__main__":
    tf.app.run()
