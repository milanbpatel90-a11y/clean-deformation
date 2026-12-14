# Jigu V2 eyewear annotations

This is the completed V2 annotation batch for 1,000 photographs of 250 products. It contains the masks from Jigu-V2.zip. The original product photographs, earlier masks, and any edits saved separately on a reviewer's device are excluded.

## Using the masks

Run `python verify.py` from this directory with Pillow installed. Then extract the ten ZIP files into a single folder. Each archive contains 100 PNG files under `masks/`, ordered by ID. Match each PNG to its source photograph using the ID and the source SHA-256 in `index.csv`. Read the grayscale values directly. Use nearest-neighbour interpolation for resizing.

The index preserves the original product grouping and split assignments of 700 training, 148 validation and 152 test images. The view codes are 0 front, 1 angled, 2 side and 3 folded or alternate.

| ID | Component |
|---|---|
| 0 | Background |
| 1, 2 | Left, right lens |
| 3, 4 | Left, right rim |
| 5 | Bridge |
| 6, 7 | Left, right temple |
| 8, 9 | Left, right hinge |
| 10, 11 | Left, right nose pad |
| 255 | Unknown, ignore |

Left and right refer to the wearer. Masks were generated from image features and earlier proposals, with selected contour corrections. The index preserves per-image review status at export. Source status refers to earlier evidence and does not transfer approval to a revised mask. Check the 84 pad estimates and 11 side views flagged for lens visibility. Flags do not establish accuracy. This commit does not change training eligibility or grant rights to the source photographs.
