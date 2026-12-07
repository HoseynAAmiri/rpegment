from dataclasses import dataclass
import math


@dataclass
class Cell:
    # Input parameters
    Label: int = 0
    X: float = 0.0
    Y: float = 0.0
    Area: float = 0.0
    Peri: float = 0.0
    Feret: float = 0.0
    MinFeret: float = 0.0
    EllipMaj: float = 0.0
    Width: float = 0.0
    Height: float = 0.0
    Solidity: float = 0.0
    Neighbors: int = 0

    # Output parameters
    AoP: float = float("nan")
    FeretAR: float = float("nan")
    Compactness: float = float("nan")
    Extent: float = float("nan")
    A_hull: float = float("nan")
    P_hull: float = float("nan")
    PoN: float = float("nan")
    Poly_SR: float = float("nan")
    Poly_AR: float = float("nan")
    Poly_Ave: float = float("nan")
    Hex_SR: float = float("nan")
    Hex_AR: float = float("nan")
    Hex_Ave: float = float("nan")

    def get_output(self) -> None:
        def safe_divide(a: float, b: float) -> float:
            return a / b if b != 0 else float("nan")

        # Basic shape descriptors
        self.AoP = safe_divide(self.Area, self.Peri)
        self.FeretAR = safe_divide(self.Feret, self.MinFeret)
        self.Compactness = safe_divide(
            math.sqrt((4.0 / math.pi) * self.Area), self.EllipMaj
        )
        self.Extent = safe_divide(self.Area, (self.Width * self.Height))
        self.A_hull = safe_divide(self.Area, self.Solidity)
        self.P_hull = 6.0 * math.sqrt(safe_divide(self.A_hull, (1.5 * math.sqrt(3.0))))

        if self.Neighbors > 0:
            self.PoN = safe_divide(self.Peri, self.Neighbors)

        if self.Neighbors < 3:
            # Cannot compute polygonality metrics with fewer than 3 neighbors
            return

        # Polygonality metrics based on the number of sides (neighbors)
        n = self.Neighbors
        tan_pi_n = math.tan(math.pi / n)
        denom_poly = math.sqrt((4.0 * self.Area) / (n * (1.0 / tan_pi_n)))

        term_poly_sr = safe_divide(self.PoN, denom_poly)
        self.Poly_SR = 1.0 - abs(1.0 - term_poly_sr)

        denom_poly_ar = 0.25 * n * self.PoN**2 * (1.0 / tan_pi_n)
        term_poly_ar = safe_divide(self.Area, denom_poly_ar)
        self.Poly_AR = 1.0 - abs(1.0 - term_poly_ar)

        self.Poly_Ave = 10.0 * (self.Poly_SR + self.Poly_AR) / 2.0

        # Hexagonality metrics based on a convex regular hexagon
        # Calculating apothems and sides
        sqrt3 = math.sqrt(3.0)
        apoth1 = (sqrt3 * self.Peri) / 12.0
        apoth2 = (sqrt3 * self.Feret) / 4.0
        apoth3 = self.MinFeret / 2.0
        side1 = self.Peri / 6.0
        side2 = self.Feret / 2.0
        side3 = self.MinFeret / sqrt3
        side4 = self.P_hull / 6.0

        # Unique area calculations
        area_uniq = [
            0.5 * (3.0 * sqrt3) * side1**2,
            0.5 * (3.0 * sqrt3) * side2**2,
            0.5 * (3.0 * sqrt3) * side3**2,
            3.0 * side1 * apoth2,
            3.0 * side1 * apoth3,
            3.0 * side2 * apoth3,
            3.0 * side4 * apoth1,
            3.0 * side4 * apoth2,
            3.0 * side4 * apoth3,
            self.A_hull,
            self.Area,
        ]

        # Calculate area ratios
        area_ratio = 0.0
        jv = 0
        n_area = len(area_uniq)
        for ib in range(n_area):
            a_ib = area_uniq[ib]
            for ic in range(ib + 1, n_area):
                term = safe_divide(a_ib, area_uniq[ic])
                area_ratio += 1.0 - abs(1.0 - term)
                jv += 1
        self.Hex_AR = safe_divide(area_ratio, jv)

        # Additional apothems for perimeter calculations
        apoth4 = (sqrt3 * self.P_hull) / 12.0
        apoth5 = math.sqrt((4.0 * self.A_hull) / (4.5 * sqrt3))

        # Unique perimeter calculations
        perim_uniq = [
            math.sqrt((24.0 * self.Area) / sqrt3),
            math.sqrt((24.0 * self.A_hull) / sqrt3),
            self.Peri,
            self.P_hull,
            3.0 * self.Feret,
            6.0 * self.MinFeret / sqrt3,
            safe_divide(2.0 * self.Area, apoth1),
            safe_divide(2.0 * self.Area, apoth2),
            safe_divide(2.0 * self.Area, apoth3),
            safe_divide(2.0 * self.Area, apoth4),
            safe_divide(2.0 * self.Area, apoth5),
            safe_divide(2.0 * self.A_hull, apoth1),
            safe_divide(2.0 * self.A_hull, apoth2),
            safe_divide(2.0 * self.A_hull, apoth3),
        ]

        # Calculate perimeter ratios
        perim_ratio = 0.0
        jv = 0
        n_perim = len(perim_uniq)
        for ib in range(n_perim):
            p_ib = perim_uniq[ib]
            for ic in range(ib + 1, n_perim):
                term = safe_divide(p_ib, perim_uniq[ic])
                perim_ratio += 1.0 - abs(1.0 - term)
                jv += 1
        self.Hex_SR = safe_divide(perim_ratio, jv)

        # Average hexagonality measure
        self.Hex_Ave = 10.0 * (self.Hex_AR + self.Hex_SR) / 2.0
