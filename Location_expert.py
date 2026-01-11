import numpy as np
import cv2

def Location_expert(pred, p, img_height, theta):
    """
    Find the BBox based on the location information provided by the signal.
    """

    p_absolute = p * img_height

    filtered_pred = []
    for box in pred:
        center_y = box[1] * img_height
        distance = abs(center_y - p_absolute) / img_height
        d_score = (theta - distance) / theta
        if 0 <= d_score <= 1:
            box_with_score = box.copy()
            filtered_pred.append(box_with_score)
    return np.array(filtered_pred)

def resize_image(image, size, letterbox_image=True):
    """
    Adjust the image according to the letterbox mode.
    """
    ih, iw, _ = image.shape
    h, w = size

    if letterbox_image:
        scale = min(w / iw, h / ih)
        nw = int(iw * scale)
        nh = int(ih * scale)
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        image_back = np.ones((h, w, 3), dtype=np.uint8) * 128
        image_back[(h - nh) // 2: (h - nh) // 2 + nh,
        (w - nw) // 2:(w - nw) // 2 + nw, :] = image
    else:
        image_back = image

    return image_back

def cod_trf(result, pre, after):
    """
    Convert the preprocessed image back to its original image.
    """
    res = np.array(result)
    if len(res) == 0:
        return res

    x, y, w, h, conf, cls = res.transpose((1, 0))
    x1, y1, x2, y2 = xywh2xyxy(x, y, w, h)
    h_pre, w_pre, _ = pre.shape
    h_after, w_after, _ = after.shape
    scale = max(w_pre / w_after, h_pre / h_after)
    h_pre, w_pre = h_pre / scale, w_pre / scale
    x_move, y_move = abs(w_pre - w_after) // 2, abs(h_pre - h_after) // 2
    ret_x1, ret_x2 = (x1 - x_move) * scale, (x2 - x_move) * scale
    ret_y1, ret_y2 = (y1 - y_move) * scale, (y2 - y_move) * scale
    ret = np.array([ret_x1, ret_y1, ret_x2, ret_y2, conf, cls]).transpose((1, 0))
    return ret

def xywh2xyxy(x, y, w, h):
    x1 = x - w / 2
    y1 = y - h / 2
    x2 = x + w / 2
    y2 = y + h / 2
    return x1, y1, x2, y2

def create_region_mask(image, region_points):
    h, w = image.shape[:2]
    pts_absolute = []
    for point in region_points:
        x_rel, y_rel = point
        x_abs = int(x_rel * w)
        y_abs = int(y_rel * h)
        pts_absolute.append([x_abs, y_abs])

    pts_absolute = np.array(pts_absolute, np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask = cv2.fillPoly(mask, [pts_absolute], 255)

    return mask, pts_absolute

def apply_mask(image, mask):
    return cv2.bitwise_and(image, image, mask=mask)