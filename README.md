# TF Flow Matching
Simple examples in tensorflow implementing flow matching

- flow_match_2d.py : Fit a checkboard data distribution
- flow_match_mnist.py : Unconditional MNIST flow matching
- flow_match_mnist_cc.py: Class conditional MNIST flow matching
- flow_match_mnist_transport.py: Class conditioned flow matching modeling smooth transitions between classes. Trained with consecutive MNIST pairs e.g.: (0, 1), (1, 2), ..., (8, 9)
- flow_match_mnist_transport_cls.py: Same as previous, but now use gradients of an MNIST classifier to guide the flow velocity vectors