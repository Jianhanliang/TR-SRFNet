# Copyright (c) OpenMMLab. All rights reserved.
def nlc_to_nchw(x, hw_shape):

    H, W = hw_shape
    assert len(x.shape) == 3
    B, L, C = x.shape
    assert L == H * W, 'The seq_len doesn\'t match H, W'
    return x.transpose(1, 2).reshape(B, C, H, W)


def nchw_to_nlc(x):

    assert len(x.shape) == 4
    return x.flatten(2).transpose(1, 2).contiguous()
