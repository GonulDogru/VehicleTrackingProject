import os
import io
import glob
import tensorflow as tf
from PIL import Image

def create_tf_example(img_path, label_path, class_names):
    with tf.io.gfile.GFile(img_path, 'rb') as fid:
        encoded_jpg = fid.read()

    image = Image.open(io.BytesIO(encoded_jpg))
    width, height = image.size

    xmins, xmaxs, ymins, ymaxs = [], [], [], []
    classes_text, classes = [], []

    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue

                cid, x, y, w, h = map(float, parts)
                cid = int(cid)

                # Güvenlik: tanımsız sınıfları atla
                if cid < 0 or cid >= len(class_names):
                    continue

                xmins.append(x - w / 2)
                xmaxs.append(x + w / 2)
                ymins.append(y - h / 2)
                ymaxs.append(y + h / 2)
                classes_text.append(class_names[cid].encode('utf8'))
                classes.append(cid + 1)  # TF ids start at 1

    tf_example = tf.train.Example(
        features=tf.train.Features(
            feature={
                'image/height': tf.train.Feature(int64_list=tf.train.Int64List(value=[height])),
                'image/width': tf.train.Feature(int64_list=tf.train.Int64List(value=[width])),
                'image/filename': tf.train.Feature(
                    bytes_list=tf.train.BytesList(value=[os.path.basename(img_path).encode()])
                ),
                'image/source_id': tf.train.Feature(
                    bytes_list=tf.train.BytesList(value=[os.path.basename(img_path).encode()])
                ),
                'image/encoded': tf.train.Feature(bytes_list=tf.train.BytesList(value=[encoded_jpg])),
                'image/format': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b'jpg'])),
                'image/object/bbox/xmin': tf.train.Feature(float_list=tf.train.FloatList(value=xmins)),
                'image/object/bbox/xmax': tf.train.Feature(float_list=tf.train.FloatList(value=xmaxs)),
                'image/object/bbox/ymin': tf.train.Feature(float_list=tf.train.FloatList(value=ymins)),
                'image/object/bbox/ymax': tf.train.Feature(float_list=tf.train.FloatList(value=ymaxs)),
                'image/object/class/text': tf.train.Feature(
                    bytes_list=tf.train.BytesList(value=classes_text)
                ),
                'image/object/class/label': tf.train.Feature(
                    int64_list=tf.train.Int64List(value=classes)
                ),
            }
        )
    )
    return tf_example


def convert(split):
    img_dir = f'datasets/traffic_vehicles_tf/images/{split}'
    lbl_dir = f'datasets/traffic_vehicles_tf/labels/{split}'
    out_path = f'datasets/traffic_vehicles_tf/{split}.record'

    class_names = ['Car', 'Threewheel', 'Bus', 'Truck', 'Motorbike', 'Van']

    writer = tf.io.TFRecordWriter(out_path)

    for img in glob.glob(os.path.join(img_dir, '*.jpg')):
        base = os.path.splitext(os.path.basename(img))[0]
        lbl = os.path.join(lbl_dir, base + '.txt')
        tf_example = create_tf_example(img, lbl, class_names)
        writer.write(tf_example.SerializeToString())

    writer.close()
    print(f'Created {out_path}')


if __name__ == '__main__':
    convert('train')
    convert('val')
