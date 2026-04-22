Tea Leaf Disease Classification
An end-to-end deep learning image classification pipeline designed to identify common tea leaf diseases. This project utilizes transfer learning via the VGG16 architecture to achieve 95% accuracy on unseen test data, effectively distinguishing between healthy/diseased textures.

Overview
Detecting plant diseases early is critical for agricultural yield. This project builds a convolutional neural network (CNN) to automatically classify images of tea into three categories:

Agal Leaf

Brown Blight

White Spot

While initial experiments were conducted using ResNet50, the architecture was deemed too complex (over-parameterized) for the dataset's localized textural features, resulting in overfitting. By pivoting to VGG16—a shallower, sequentially structured model—and applying aggressive regularization, the model successfully generalized to unseen data.

Key Features & Methodology
Data Augmentation: Implemented RandomFlip and RandomRotation to artificially expand the training set and prevent the model from memorizing exact image orientations.

Transfer Learning (VGG16): Leveraged pre-trained ImageNet weights. The base model was initially frozen to train a custom dense head, followed by a targeted fine-tuning phase where only the top convolutional block (Block 5) was unfrozen with a highly reduced learning rate (1e-5).

Heavy Regularization: Utilized a Dropout(0.4) layer to randomly deactivate 40% of neurons during training, forcing the network to learn robust, distributed features rather than relying on specific pixel pathways.

Strict Data Isolation: Built a rigorous 80% Train / 10% Validation / 10% Test pipeline to ensure zero data leakage and guarantee an unbiased final evaluation.

📊 Results & Performance
The final VGG16 model achieved an outstanding 95% accuracy on the completely unseen test split.

Confusion Matrix Highlights:

Agal Leaf: 100% precision and recall (25/25 correctly identified).

White Spot: 100% precision and recall (23/23 correctly identified).

Brown Blight: 90%+ accuracy, with only 3 total misclassifications out of 32 instances.

Note: The model successfully completely avoids the "U-shape" validation loss curve, indicating zero severe overfitting.

Tech Stack
Python 3.x

TensorFlow / Keras (Model building, Data pipelines, Image Augmentation)

Scikit-Learn (Classification metrics)

Matplotlib & Seaborn (Data visualization & Confusion matrix heatmaps)


