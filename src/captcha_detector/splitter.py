from PIL import Image


def split_3x3(image: Image.Image) -> list[Image.Image]:
    """Cut an image into a 3x3 grid of 9 cells.

    Cells are returned in reading order: row 0 left-to-right, then row 1, then row 2.
    Position 1 is top-left, position 9 is bottom-right.

    Pixels at the right/bottom edge that don't divide evenly by 3 are dropped.
    """
    if not isinstance(image, Image.Image):
        raise TypeError(f"Expected PIL.Image.Image, got {type(image).__name__}")

    width, height = image.size
    cell_w = width // 3
    cell_h = height // 3

    cells: list[Image.Image] = []
    for row in range(3):
        for col in range(3):
            left = col * cell_w
            upper = row * cell_h
            right = left + cell_w
            lower = upper + cell_h
            cells.append(image.crop((left, upper, right, lower)))
    return cells
