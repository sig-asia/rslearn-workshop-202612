"""Build mosaics, a NANO vs BASE comparison, a preview image and a styled QGIS project for one window group.

Run with QGIS's own Python (see make_qgis_project.sh), from this folder:
    ./make_qgis_project.sh <window group> <output prefix> '<image date label>'
"""

import glob
import os
import sys

import numpy as np
from osgeo import gdal
from PIL import Image
from qgis.core import QgsApplication, QgsProject, QgsRasterLayer

gdal.UseExceptions()

DATASET_WINDOWS = 'dataset/windows'
PIXEL_AREA_KM2 = 100 / 1_000_000

STYLE_HEADER = "<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n<qgis version=\"3.34\" styleCategories=\"AllStyleCategories\">\n  <pipe>\n"
STYLE_FOOTER = '  </pipe>\n</qgis>\n'


def to_contrast(colour: str, minimum: float, maximum: float) -> str:
    return (
        f'      <{colour}ContrastEnhancement><minValue>{minimum}</minValue><maxValue>{maximum}</maxValue>'
        f'<algorithm>StretchToMinimumMaximum</algorithm></{colour}ContrastEnhancement>\n'
    )


def to_palette_style(entries: list[tuple[int, str, int, str]], opacity: float) -> str:
    palette = ''.join(
        f'        <paletteEntry value="{value}" color="{colour}" alpha="{alpha}" label="{label}"/>\n'
        for value, colour, alpha, label in entries
    )
    return (
        STYLE_HEADER
        + f'    <rasterrenderer type="paletted" band="1" opacity="{opacity}" alphaBand="-1" nodataColor="">\n'
        + f'      <colorPalette>\n{palette}      </colorPalette>\n'
        + '    </rasterrenderer>\n'
        + STYLE_FOOTER
    )


STYLE_SENTINEL2 = (
    STYLE_HEADER
    + '    <rasterrenderer type="multibandcolor" redBand="4" greenBand="3" blueBand="2" opacity="1" alphaBand="-1" nodataColor="">\n'
    + to_contrast('red', 0, 3000)
    + to_contrast('green', 0, 3000)
    + to_contrast('blue', 0, 3000)
    + '    </rasterrenderer>\n'
    + STYLE_FOOTER
)
STYLE_SENTINEL1 = (
    STYLE_HEADER
    + '    <rasterrenderer type="singlebandgray" grayBand="1" gradient="BlackToWhite" opacity="1" alphaBand="-1" nodataColor="">\n'
    + to_contrast('', 0, 0.25).replace('<ContrastEnhancement>', '<contrastEnhancement>').replace('</ContrastEnhancement>', '</contrastEnhancement>')
    + '    </rasterrenderer>\n'
    + STYLE_FOOTER
)
STYLE_NANO = to_palette_style([(0, '#000000', 0, 'not water'), (1, '#1e78ff', 255, 'water')], 0.7)
STYLE_BASE = to_palette_style([(0, '#000000', 0, 'not water'), (1, '#d7191c', 255, 'water')], 0.7)
STYLE_COMPARISON = to_palette_style(
    [
        (0, '#000000', 0, 'neither'),
        (1, '#fdae61', 255, 'NANO only'),
        (2, '#d01c8b', 255, 'BASE only'),
        (3, '#2c7bb6', 255, 'both'),
    ],
    0.8,
)


def create_mosaic(group: str, layer: str, output_path: str, style: str) -> bool:
    sources = sorted(glob.glob(f'{DATASET_WINDOWS}/{group}/*/layers/{layer}/*/geotiff.tif'))
    if not sources:
        print(f'{layer}: no rasters, skipped')
        return False

    gdal.BuildVRT(output_path, sources)
    with open(output_path.rsplit('.', 1)[0] + '.qml', 'w') as file:
        file.write(style)
    print(f'{layer}: {len(sources)} tiles -> {output_path}')
    return True


def read_band(path: str, band: int = 1) -> np.ndarray:
    dataset = gdal.Open(path)
    return dataset.GetRasterBand(band).ReadAsArray()


def create_comparison(nano_path: str, base_path: str, output_path: str) -> np.ndarray:
    source = gdal.Open(base_path)
    nano = read_band(nano_path) == 1
    base = read_band(base_path) == 1
    comparison = nano.astype('uint8') + 2 * base.astype('uint8')

    target = gdal.GetDriverByName('GTiff').Create(
        output_path,
        source.RasterXSize,
        source.RasterYSize,
        1,
        gdal.GDT_Byte,
        options = ['COMPRESS=DEFLATE'],
    )
    target.SetGeoTransform(source.GetGeoTransform())
    target.SetProjection(source.GetProjection())
    target.GetRasterBand(1).WriteArray(comparison)
    target.FlushCache()
    with open(output_path.rsplit('.', 1)[0] + '.qml', 'w') as file:
        file.write(STYLE_COMPARISON)

    for name, mask in [('NANO', nano), ('BASE', base)]:
        print(f'{name}: water {mask.mean() * 100:.1f} %  {mask.sum() * PIXEL_AREA_KM2:.1f} km2')
    for value, label in [(1, 'NANO only'), (2, 'BASE only'), (3, 'both')]:
        print(f'{label}: {(comparison == value).sum() * PIXEL_AREA_KM2:.2f} km2')
    return comparison


def create_preview(sentinel2_path: str, nano_path: str, base_path: str, output_path: str) -> None:
    rgb = np.stack([read_band(sentinel2_path, band) for band in (4, 3, 2)]).astype('float32')
    image = np.clip(rgb / 3000 * 255, 0, 255).astype('uint8').transpose(1, 2, 0)

    def to_overlay(mask: np.ndarray, colour: list[int]) -> np.ndarray:
        overlay = image.copy()
        overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.array(colour)).astype('uint8')
        return overlay

    panels = [
        image,
        to_overlay(read_band(nano_path) == 1, [30, 120, 255]),
        to_overlay(read_band(base_path) == 1, [215, 25, 28]),
    ]
    Image.fromarray(np.concatenate(panels, axis = 1)).save(output_path)
    print(f'preview -> {output_path}')


def create_project(layers: list[tuple[str, str, bool]], output_path: str) -> None:
    QgsApplication.setPrefixPath('/Applications/QGIS.app/Contents/MacOS', True)
    application = QgsApplication([], False)
    application.initQgis()

    project = QgsProject.instance()
    root = project.layerTreeRoot()
    for path, title, is_visible in layers:
        layer = QgsRasterLayer(os.path.abspath(path), title)
        if not layer.isValid():
            raise SystemExit(f'invalid layer {path}')
        _, is_loaded = layer.loadNamedStyle(os.path.abspath(path.rsplit('.', 1)[0] + '.qml'))
        if not is_loaded:
            raise SystemExit(f'style not loaded for {path}')
        project.addMapLayer(layer, False)
        root.insertLayer(0, layer)
        root.findLayer(layer.id()).setItemVisibilityChecked(is_visible)

    project.setCrs(project.mapLayers()[next(iter(project.mapLayers()))].crs())
    project.writeEntryBool('Paths', '/Absolute', False)
    project.write(os.path.abspath(output_path))
    application.exitQgis()
    print(f'project -> {output_path}')


def main() -> None:
    group, prefix, date_label = sys.argv[1:4]
    sentinel2_path = f'{prefix}_sentinel2.vrt'
    sentinel1_path = f'{prefix}_sentinel1.vrt'
    nano_path = f'{prefix}_nano.vrt'
    base_path = f'{prefix}_base.vrt'
    comparison_path = f'{prefix}_comparison.tif'

    create_mosaic(group, 'sentinel2_l2a', sentinel2_path, STYLE_SENTINEL2)
    has_sentinel1 = create_mosaic(group, 'sentinel1', sentinel1_path, STYLE_SENTINEL1)
    create_mosaic(group, 'output_nano', nano_path, STYLE_NANO)
    create_mosaic(group, 'output', base_path, STYLE_BASE)
    create_comparison(nano_path, base_path, comparison_path)
    create_preview(sentinel2_path, nano_path, base_path, f'{prefix}_preview.png')

    layers = [(sentinel2_path, f'Sentinel-2 true colour, {date_label}', True)]
    if has_sentinel1:
        layers.append((sentinel1_path, 'Sentinel-1 VV (dark = water)', False))
    layers += [
        (nano_path, 'NANO water', False),
        (base_path, 'BASE water', False),
        (comparison_path, 'NANO vs BASE', True),
    ]
    create_project(layers, f'{prefix}_flood.qgz')


if __name__ == '__main__':
    main()
