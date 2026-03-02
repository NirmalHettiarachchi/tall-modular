import time

import tensorflow.compat.v1 as tf

from tall.cluster.interactor import CTRL_Model
from tall.cluster.predictor import do_eval_slidingclips
from tall.cluster.service_registry import ServiceRegistry
from tall.common.pickle_utils import load_pickle
from tall.data_access.storage import KafkaEventBus
from tall.data_access.storage import K8sVolumeStore
from tall.data_access.storage import MongoMetadataStore

tf.disable_v2_behavior()


class DeploymentManager(object):
    """Coordinates service wiring and training execution."""

    def __init__(self):
        self.registry = ServiceRegistry()

    def register_default_services(self):
        self.registry.register("interactor", CTRL_Model)
        self.registry.register("predictor_eval", do_eval_slidingclips)
        self.registry.register("artifact_loader", load_pickle)
        self.registry.register("volume_store", K8sVolumeStore())
        self.registry.register("metadata_store", MongoMetadataStore())
        self.registry.register("event_bus", KafkaEventBus())


def run_training():
    initial_steps = 0
    max_steps = 20000
    batch_size = 56
    train_csv_path = "./exp_data/TACoS/train_clip-sentvec.pkl"
    test_csv_path = "./exp_data/TACoS/test_clip-sentvec.pkl"
    test_feature_dir = "../TACOS/Interval128_256_overlap0.8_c3d_fc6/"
    train_feature_dir = "../TACOS/Interval64_128_256_512_overlap0.8_c3d_fc6/"

    deployment_manager = DeploymentManager()
    deployment_manager.register_default_services()

    model_cls = deployment_manager.registry.get("interactor")
    eval_fn = deployment_manager.registry.get("predictor_eval")
    loader_fn = deployment_manager.registry.get("artifact_loader")
    metadata_store = deployment_manager.registry.get("metadata_store")
    event_bus = deployment_manager.registry.get("event_bus")
    metadata_store.upsert(
        "training_config",
        {
            "max_steps": max_steps,
            "batch_size": batch_size,
            "train_csv_path": train_csv_path,
            "test_csv_path": test_csv_path,
            "test_feature_dir": test_feature_dir,
            "train_feature_dir": train_feature_dir,
        },
    )
    event_bus.publish("deployment.started", {"service": "tall", "max_steps": max_steps})

    model = model_cls(batch_size, train_csv_path, test_csv_path, test_feature_dir, train_feature_dir)
    test_result_output = open("ctrl_test_results.txt", "w")
    with tf.Graph().as_default():
        loss_align_reg, vs_train_op, vs_eval_op, offset_pred, loss_reg = model.construct_model()
        gpu_options = tf.GPUOptions(per_process_gpu_memory_fraction=0.2)
        sess = tf.Session(config=tf.ConfigProto(gpu_options=gpu_options))
        init = tf.global_variables_initializer()
        sess.run(init)
        for step in range(max_steps):
            start_time = time.time()
            feed_dict = model.fill_feed_dict_train_reg()
            _, loss_value, offset_pred_v, loss_reg_v = sess.run(
                [vs_train_op, loss_align_reg, offset_pred, loss_reg],
                feed_dict=feed_dict,
            )
            duration = time.time() - start_time

            if step % 5 == 0:
                print(("Step %d: loss = %.3f (%.3f sec)" % (step, loss_value, duration)))

            if (step + 1) % 2000 == 0:
                print("Start to test:-----------------\n")
                movie_length_info = loader_fn("./video_allframes_info.pkl")
                eval_fn(sess, vs_eval_op, model, movie_length_info, step + 1, test_result_output)
                event_bus.publish("predictor.eval.completed", {"step": step + 1})


def main(_):
    run_training()


if __name__ == "__main__":
    tf.app.run()
