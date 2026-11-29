#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Sep 19 09:39:22 2026

@author: janvonplaten
"""

from PIL import Image
import os

cwd = os.getcwd()

add_folder = "Train"

input_folder = "Face"
output_folder = "Turn"

os.makedirs(os.path.join(cwd, add_folder, output_folder), exist_ok=True)

for filename in os.listdir(os.path.join(cwd, add_folder, input_folder)):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        if int(filename[4]) == 1:
            stem, ext = os.path.splitext(filename)

            # Bild öffnen
            img = Image.open(os.path.join(cwd, add_folder, input_folder, filename))

            img_rotated = img.rotate(-2, expand=False, fillcolor=(128, 128, 128))

            # Speichern
            neu = stem + "358" + ext       
            img_rotated.save(os.path.join(cwd, add_folder, output_folder, neu))

            img_rotated = img.rotate(-4, expand=False, fillcolor=(128, 128, 128))

            # Speichern
            neu = stem + "356" + ext       
            img_rotated.save(os.path.join(cwd, add_folder, output_folder, neu))

            img_rotated = img.rotate(-6, expand=False, fillcolor=(128, 128, 128))

            # Speichern
            neu = stem + "354" + ext       
            img_rotated.save(os.path.join(cwd, add_folder, output_folder, neu))

            img_rotated = img.rotate(2, expand=False, fillcolor=(128, 128, 128))

            # Speichern

            neu = stem + "002" + ext       
            img_rotated.save(os.path.join(cwd, add_folder, output_folder, neu))

            img_rotated = img.rotate(4, expand=False, fillcolor=(128, 128, 128))

            # Speichern

            neu = stem + "004" + ext       
            img_rotated.save(os.path.join(cwd, add_folder, output_folder, neu))

            img_rotated = img.rotate(6, expand=False, fillcolor=(128, 128, 128))

            # Speichern

            neu = stem + "006" + ext       
            img_rotated.save(os.path.join(cwd, add_folder, output_folder, neu))