import os
import numpy as np


class VisualPreprocessor(object):
    """Builds contextualized visual features from sliding clip descriptors."""

    def __init__(self, context_size=128):
        self.context_size = context_size

    def get_context_window(self, sliding_clip_path, clip_name, win_length):
        movie_name = clip_name.split("_")[0]
        start = int(clip_name.split("_")[1])
        end = int(clip_name.split("_")[2].split(".")[0])
        clip_length = self.context_size
        left_context_feats = np.zeros([win_length, 4096], dtype=np.float32)
        right_context_feats = np.zeros([win_length, 4096], dtype=np.float32)
        last_left_feat = np.load(sliding_clip_path + clip_name)
        last_right_feat = np.load(sliding_clip_path + clip_name)

        for k in range(win_length):
            left_context_start = start - clip_length * (k + 1)
            left_context_end = start - clip_length * k
            right_context_start = end + clip_length * k
            right_context_end = end + clip_length * (k + 1)
            left_context_name = movie_name + "_" + str(left_context_start) + "_" + str(left_context_end) + ".npy"
            right_context_name = movie_name + "_" + str(right_context_start) + "_" + str(right_context_end) + ".npy"

            if os.path.exists(sliding_clip_path + left_context_name):
                left_context_feat = np.load(sliding_clip_path + left_context_name)
                last_left_feat = left_context_feat
            else:
                left_context_feat = last_left_feat

            if os.path.exists(sliding_clip_path + right_context_name):
                right_context_feat = np.load(sliding_clip_path + right_context_name)
                last_right_feat = right_context_feat
            else:
                right_context_feat = last_right_feat

            left_context_feats[k] = left_context_feat
            right_context_feats[k] = right_context_feat

        return np.mean(left_context_feats, axis=0), np.mean(right_context_feats, axis=0)

    def compose_feature(self, sliding_clip_path, clip_name, center_feature, win_length):
        left_context_feat, right_context_feat = self.get_context_window(sliding_clip_path, clip_name, win_length)
        return np.hstack((left_context_feat, center_feature, right_context_feat))

