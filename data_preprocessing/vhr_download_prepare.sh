#!/usr/bin/env bash

export ZIP_DIR="/work/utr_s6enrodr/data/vhr/zip_dir"
export MET_DIR="/work/utr_s6enrodr/data/metadata"
export IMG_DIR="/work/utr_s6enrodr/data/vhr/image"
export MSK_DIR="/work/utr_s6enrodr/data/vhr/mask"

mkdir -p "$ZIP_DIR"
mkdir -p "$MET_DIR"
mkdir -p "$IMG_DIR"
mkdir -p "$MSK_DIR"

wget -O "$MET_DIR/metadata.csv" \
  "https://zenodo.org/records/14884819/files/metadata.csv"

wget -O "$ZIP_DIR/test.zip" \
  "https://zenodo.org/records/14884819/files/test.zip"

wget -O "$ZIP_DIR/validation.zip" \
  "https://zenodo.org/records/14884819/files/validation.zip"

wget -O "$ZIP_DIR/train.zip" \
  "https://zenodo.org/records/14884819/files/train.zip"

wget -O "$MET_DIR/tile_geometries.gpkg" \
  "https://zenodo.org/records/18071422/files/tile_geometries.gpkg"

echo "Downloads complete -> $ZIP_DIR"

unzip -q -o "$ZIP_DIR/test.zip" -d "$ZIP_DIR"
unzip -q -o "$ZIP_DIR/validation.zip" -d "$ZIP_DIR"
unzip -q -o "$ZIP_DIR/train.zip" -d "$ZIP_DIR"

cp -R "$ZIP_DIR/train/image/." "$IMG_DIR/"
cp -R "$ZIP_DIR/validation/image/." "$IMG_DIR/"
cp -R "$ZIP_DIR/test/image/." "$IMG_DIR/"

cp -R "$ZIP_DIR/train/mask/." "$MSK_DIR/"
cp -R "$ZIP_DIR/validation/mask/." "$MSK_DIR/"
cp -R "$ZIP_DIR/test/mask/." "$MSK_DIR/"

rm -rf -- "$ZIP_DIR"

echo "Dataset download completed -> $IMG_DIR."