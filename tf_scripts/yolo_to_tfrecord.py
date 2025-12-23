import os
import tensorflow as tf
from PIL import Image
import io

# PATHS (KENDİ PROJENE GÖRE SABİT)
BASE_DATASET_PATH = r"C:\Users\Gonul\Desktop\VehicleTrackingProject\datasets\traffic_vehicles\archive (1)\Traffic Dataset"
TFRECORD_OUTPUT_PATH = r"C:\Users\Gonul\Desktop\VehicleTrackingProject\tf_data"

CLASSES = {
    0: "Car",
    1: "Threewheel",
    2: "Bus",
    3: "Truck",
    4: "Motorbike",
    5: "Van"
}

def create_tf_example(image_path, label_path):
    with tf.io.gfile.GFile(image_path, 'rb') as fid:
        encoded_image = fid.read()

    image = Image.open(io.BytesIO(encoded_image))
    width, height = image.size

    xmins, xmaxs, ymins, ymaxs = [], [], [], []
    classes_text, classes = [], []

    if not os.path.exists(label_path):
        return None

    with open(label_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            class_id = int(parts[0])
            x_center, y_center, w, h = map(float, parts[1:])
            
            if class_id not in CLASSES:
                continue


            xmin = x_center - w / 2
            xmax = x_center + w / 2
            ymin = y_center - h / 2
            ymax = y_center + h / 2

            xmins.append(xmin)
            xmaxs.append(xmax)
            ymins.append(ymin)
            ymaxs.append(ymax)

            classes_text.append(CLASSES[class_id].encode('utf8'))
            classes.append(class_id + 1)  # TF = 1-based

    tf_example = tf.train.Example(features=tf.train.Features(feature={
        'image/height': tf.train.Feature(int64_list=tf.train.Int64List(value=[height])),
        'image/width': tf.train.Feature(int64_list=tf.train.Int64List(value=[width])),
        'image/filename': tf.train.Feature(bytes_list=tf.train.BytesList(value=[os.path.basename(image_path).encode('utf8')])),
        'image/source_id': tf.train.Feature(bytes_list=tf.train.BytesList(value=[os.path.basename(image_path).encode('utf8')])),
        'image/encoded': tf.train.Feature(bytes_list=tf.train.BytesList(value=[encoded_image])),
        'image/format': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b'jpg'])),
        'image/object/bbox/xmin': tf.train.Feature(float_list=tf.train.FloatList(value=xmins)),
        'image/object/bbox/xmax': tf.train.Feature(float_list=tf.train.FloatList(value=xmaxs)),
        'image/object/bbox/ymin': tf.train.Feature(float_list=tf.train.FloatList(value=ymins)),
        'image/object/bbox/ymax': tf.train.Feature(float_list=tf.train.FloatList(value=ymaxs)),
        'image/object/class/text': tf.train.Feature(bytes_list=tf.train.BytesList(value=classes_text)),
        'image/object/class/label': tf.train.Feature(int64_list=tf.train.Int64List(value=classes)),
    }))
    return tf_example

def convert(split):
    writer = tf.io.TFRecordWriter(os.path.join(TFRECORD_OUTPUT_PATH, f"{split}.record"))
    image_dir = os.path.join(BASE_DATASET_PATH, "images", split)
    label_dir = os.path.join(BASE_DATASET_PATH, "labels", split)

    for image_file in os.listdir(image_dir):
        if not image_file.lower().endswith(".jpg"):
            continue

        image_path = os.path.join(image_dir, image_file)
        label_path = os.path.join(label_dir, image_file.replace(".jpg", ".txt"))

        tf_example = create_tf_example(image_path, label_path)
        if tf_example:
            writer.write(tf_example.SerializeToString())

    writer.close()
    print(f"{split}.record oluşturuldu")

if __name__ == "__main__":
    convert("train")
    convert("val")
