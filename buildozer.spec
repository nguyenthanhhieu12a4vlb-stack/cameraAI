[app]
title = Phone Camera Pro AI
package.name = phonecameraproai
package.domain = com.flagshipcam
p4a.branch = v2024.01.21

source.dir = .
source.include_exts = py,png,jpg,kv,atlas,onnx,json,cube
source.exclude_dirs = tests,bin,.github,output,__pycache__

version = 3.0.0
requirements = python3,kivy==2.3.0,numpy,pillow,opencv

orientation = portrait
fullscreen = 1

android.permissions = CAMERA,WRITE_EXTERNAL_STORAGE,READ_EXTERNAL_STORAGE,READ_MEDIA_IMAGES
android.api = 34
android.minapi = 24
android.ndk = 25b
android.archs = arm64-v8a
android.allow_backup = True
android.accept_sdk_license = True

[buildozer]
log_level = 2
warn_on_root = 1
