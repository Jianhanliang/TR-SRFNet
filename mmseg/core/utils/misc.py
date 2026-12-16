# Copyright (c) OpenMMLab. All rights reserved.
def add_prefix(inputs, prefix):


    outputs = dict()
    for name, value in inputs.items():
        outputs[f'{prefix}.{name}'] = value

    return outputs
