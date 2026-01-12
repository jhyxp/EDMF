Dataset

The ABA signals and images used in this paper are all collected from experimental tracks. There are a total of 8100 images, with each grayscale image having 2048×2048 pixels, representing an actual track distance of 2.0267m. Each image is numbered according to the order of collection, and the mileage of the image can be calculated based on the number of each image. In the experiment, the speed of the track inspection car ranges from 0 to 90km/h, with a data sampling frequency of 5000Hz. The output information includes comprehensive mileage, comprehensive meters, comprehensive speed, and left vertical axis acceleration. Based on information such as comprehensive mileage, the signal data is intercepted and numbered in order, ensuring that ABA signals and images with the same number correspond one-to-one.

Experiments

First, YOLOv8 and ViT are used to train image and signal data respectively. Then, the trained weights are used to validate the validation set, during which a positioning expert and a classification expert are established to complete expert decision fusion.
