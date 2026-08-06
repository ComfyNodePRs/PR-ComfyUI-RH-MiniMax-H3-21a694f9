"""扁平权重根目录的文件名分类。

该目录没有 sidecar，文件名是唯一线索。约定内的名字照常分出类型和分区；
约定外的 `.safetensors` **不丢弃**，标成 unknown 后在每个组件下拉里都列出来，
由操作者按文件名自己判断——线上确实存在 `MiniMax-H3-Ref2VA_Bf16.safetensors`
这类下划线命名，隐藏它们只会让人以为模型没上传。
"""
import unittest

from minimax_h3_nodes.runtime.h3_settings import (
    UNKNOWN_COMPONENT_KIND,
    classify_weight_filename,
)


class ClassifyWeightFilenameTests(unittest.TestCase):
    def test_canonical_names_keep_their_kind_and_partition(self):
        self.assertEqual(
            classify_weight_filename("MiniMax-H3-Ref2VA-int8_convrot.safetensors"),
            ("transformer", "ref2va"),
        )
        self.assertEqual(
            classify_weight_filename("MiniMax-H3-FL2VA-int8_convrot.safetensors"),
            ("transformer", "fl2va"),
        )
        self.assertEqual(
            classify_weight_filename("MiniMax-H3-video_vae.safetensors"),
            ("video_vae", None),
        )
        self.assertEqual(
            classify_weight_filename("qwen3-vl-32b-int8_convrot.safetensors"),
            ("text_encoder", None),
        )

    def test_platform_spellings_of_the_partition_are_recognised(self):
        """线上实际发布的两种写法：下划线分隔，以及 FL2V 这个少一个 A 的拼法。"""

        self.assertEqual(
            classify_weight_filename("MiniMax-H3-Ref2VA_Bf16.safetensors"),
            ("transformer", "ref2va"),
        )
        self.assertEqual(
            classify_weight_filename("MiniMax-H3-FL2V_Bf16.safetensors"),
            ("transformer", "fl2va"),
        )

    def test_unconventional_names_are_offered_not_dropped(self):
        """认不出分区的也要列出来，只是类型/分区交给操作者。"""

        for name in (
            "MiniMax-H3-something-else.safetensors",
            "totally_custom_weights.safetensors",
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    classify_weight_filename(name),
                    (UNKNOWN_COMPONENT_KIND, None),
                )

    def test_non_weight_files_and_shards_stay_out(self):
        for name in ("README.md", "config.json", "notes.txt",
                     "model-00001-of-00013.safetensors"):
            with self.subTest(name=name):
                self.assertIsNone(classify_weight_filename(name))


if __name__ == "__main__":
    unittest.main()
