# Data directory

Place your Haar cascade classifier XML files here.

Required file:
- `haarcascade_frontalface_default.xml` - Pre-trained face detection model

You can download it from OpenCV's GitHub:
https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml

Or if you have OpenCV installed via pip, it's usually located at:
`{python_path}/site-packages/cv2/data/haarcascade_frontalface_default.xml`

Note: The application will try to use the built-in OpenCV cascade if this file is not found.
