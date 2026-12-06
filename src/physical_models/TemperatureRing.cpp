// The ring network: the thermal network of a two-leg core (U, UI, UR, UT, C). Both legs and both yokes stand where
// they are, at full depth: no half model, nothing mirrored. Temperature.cpp calls these members only when
// resolveRing() has set _ringTopology; every other core keeps the concentric network and its three-column lateral
// path unchanged.

#include "physical_models/Temperature.h"
#include "physical_models/TemperatureRing.h"
#include "physical_models/ThermalResistance.h"
#include "support/Exceptions.h"
#include "support/Logger.h"
#include "support/Utils.h"
#include "Constants.h"
#include "Defaults.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>
#include <variant>

namespace OpenMagnetics {

bool isTwoLegRingFamily(MAS::CoreShapeFamily family) {
    switch (family) {
        case MAS::CoreShapeFamily::U:
        case MAS::CoreShapeFamily::UI:
        case MAS::CoreShapeFamily::UR:
        case MAS::CoreShapeFamily::UT:
        case MAS::CoreShapeFamily::C:
            return true;
        default:
            return false;
    }
}

namespace {

// Upstream's end-face clip (ABT #1816, Temperature::inWindowFractionAtRadius) on any axis-aligned rectangle: the
// length of the wrap of `radius` about a leg that lies inside [xLo, xHi] x [zLo, zHi]. The frame is the leg's own:
// its axis at x = 0, z = 0. Straight runs and arcs are cut at the rectangle's edges and each piece is judged by its
// midpoint. An IRREGULAR former is taken as RECTANGULAR, as computeTurnLengthAtRadius takes it.
double wrapLengthInside(double radius, ColumnShape shape, double halfWidth, double halfDepth,
                        double xLo, double xHi, double zLo, double zHi) {
    auto inside = [&](double x, double z) { return x >= xLo && x <= xHi && z >= zLo && z <= zHi; };
    auto runAlongZ = [&](double x, double z0, double z1) {
        if (x < xLo || x > xHi) return 0.0;
        return std::max(0.0, std::min(z1, zHi) - std::max(z0, zLo));
    };
    auto runAlongX = [&](double z, double x0, double x1) {
        if (z < zLo || z > zHi) return 0.0;
        return std::max(0.0, std::min(x1, xHi) - std::max(x0, xLo));
    };
    auto arc = [&](double cx, double cz, double R, double a0, double a1) {
        double cuts[10];
        int n = 0;
        cuts[n++] = a0;
        auto crossings = [&](double offset, bool alongX) {   // the circle meets x = offset (alongX) or z = offset
            const double c = (offset - (alongX ? cx : cz)) / R;
            if (std::abs(c) > 1.0) return;
            const double base = alongX ? std::acos(c) : std::asin(c);
            const double candidates[2] = {base, alongX ? -base : std::numbers::pi - base};
            for (double a : candidates) {
                while (a < a0) a += 2.0 * std::numbers::pi;
                while (a > a0 + 2.0 * std::numbers::pi) a -= 2.0 * std::numbers::pi;
                if (a > a0 && a < a1) cuts[n++] = a;
            }
        };
        crossings(xHi, true); crossings(xLo, true);
        crossings(zLo, false); crossings(zHi, false);
        cuts[n++] = a1;
        std::sort(cuts, cuts + n);
        double in = 0.0;
        for (int k = 0; k + 1 < n; ++k) {
            const double m = 0.5 * (cuts[k] + cuts[k + 1]);
            if (inside(cx + R * std::cos(m), cz + R * std::sin(m))) in += R * (cuts[k + 1] - cuts[k]);
        }
        return in;
    };
    const double r = std::max(radius, 1e-6), pi = std::numbers::pi;
    if (shape == ColumnShape::ROUND) {
        return arc(0.0, 0.0, r, 0.0, 2.0 * pi);
    }
    const double c = std::max(r - halfWidth, 1e-6);   // the corner radius, as computeTurnLengthAtRadius counts it
    return runAlongZ(halfWidth + c, -halfDepth, halfDepth) + runAlongZ(-halfWidth - c, -halfDepth, halfDepth) +
           runAlongX(halfDepth + c, -halfWidth, halfWidth) + runAlongX(-halfDepth - c, -halfWidth, halfWidth) +
           arc(halfWidth, halfDepth, c, 0.0, pi / 2.0) + arc(-halfWidth, halfDepth, c, pi / 2.0, pi) +
           arc(-halfWidth, -halfDepth, c, pi, 1.5 * pi) + arc(halfWidth, -halfDepth, c, 1.5 * pi, 2.0 * pi);
}

std::string millimetres(double metres) {
    return std::to_string(metres * 1000.0) + " mm";
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// The ring description (spec D1.2, D2)
// ---------------------------------------------------------------------------------------------------------------

void Temperature::resolveRing() {
    auto core = _magnetic.get_core();
    auto processed = core.get_processed_description();
    if (!processed) {
        throw CoreNotProcessedException("the thermal network of a two-leg core");
    }
    const auto columns = processed->get_columns();
    const std::string family(magic_enum::enum_name(core.get_shape_family()));
    // A ring family that fails these checks is broken data, not a case to fall back from.
    if (columns.size() != 2) {
        throw InvalidInputException(ErrorCode::INVALID_CORE_DATA,
            "Temperature: a " + family + " core must have two legs; this one has " + std::to_string(columns.size()) + " columns");
    }
    for (const auto& column : columns) {
        if (column.get_coordinates().size() < 3 || std::abs(column.get_coordinates()[2]) > 1e-12) {
            throw InvalidInputException(ErrorCode::INVALID_CORE_DATA,
                "Temperature: a leg of this " + family + " core does not stand at z = 0");
        }
    }
    const size_t lower = columns[0].get_coordinates()[0] <= columns[1].get_coordinates()[0] ? 0 : 1;
    const std::array<size_t, 2> order = {lower, 1 - lower};
    const auto& c0 = columns[order[0]];
    const auto& c1 = columns[order[1]];
    if (std::abs(c1.get_coordinates()[0] - c0.get_coordinates()[0]) < (c0.get_width() + c1.get_width()) / 2.0) {
        throw InvalidInputException(ErrorCode::INVALID_CORE_DATA,
            "Temperature: the two legs of this " + family + " core overlap in x");
    }
    const auto windows = processed->get_winding_windows();
    if (windows.empty() || !windows[0].get_width() || !windows[0].get_height()) {
        throw InvalidInputException(ErrorCode::INVALID_CORE_DATA,
            "Temperature: the winding window of this " + family + " core has no width or height");
    }

    RingTopology ring;
    for (size_t rank = 0; rank < 2; ++rank) {
        const auto& column = columns[order[rank]];
        RingLeg& leg = ring.legs[rank];
        leg.columnIndex = order[rank];
        leg.axisX = column.get_coordinates()[0];
        leg.width = column.get_width();
        leg.depth = column.get_depth();
        leg.height = column.get_height();
        leg.area = column.get_area();
        leg.shape = column.get_shape();
        leg.sign = rank == 0 ? 1.0 : -1.0;
    }
    // The window's far face is taken from the window width, as the three-column code does; a UR's legs differ, so
    // its second leg's own face can stand elsewhere (1.6 mm on UR 64/40/20).
    ring.nearFaceX = ring.legs[0].axisX + ring.legs[0].width / 2.0;
    ring.farFaceX = ring.nearFaceX + windows[0].get_width().value();
    const double secondLegFace = ring.legs[1].axisX - ring.legs[1].width / 2.0;
    if (std::abs(secondLegFace - ring.farFaceX) > 1e-6) {
        OM_DEBUG_M("Temperature", "Two-leg core: the window's far face is taken at " + millimetres(ring.farFaceX) +
                   " from the window width; the second leg's face stands at " + millimetres(secondLegFace));
    }
    ring.planMinX = ring.legs[0].axisX - ring.legs[0].width / 2.0;
    ring.planMaxX = ring.legs[1].axisX + ring.legs[1].width / 2.0;
    ring.windowHeight = windows[0].get_height().value();
    ring.coreWidth = processed->get_width();
    ring.coreDepth = processed->get_depth();
    ring.xMid = (ring.planMinX + ring.planMaxX) / 2.0;

    // Yokes: the plate of a piece-and-plate core is the top yoke, B2 thick; otherwise the two halves share the height.
    const double yokes = processed->get_height() - ring.legs[0].height;
    ring.topYoke = yokes / 2.0;
    ring.bottomYoke = yokes / 2.0;
    if (core.get_functional_description().get_type() == CoreType::PIECE_AND_PLATE) {
        auto dimensions = flatten_dimensions(core.resolve_shape().get_dimensions().value());
        if (dimensions.contains("B2")) {
            ring.topYoke = dimensions["B2"];
            ring.bottomYoke = yokes - dimensions["B2"];
        }
    }
    if (!(ring.topYoke > 0) || !(ring.bottomYoke > 0)) {
        throw InvalidInputException(ErrorCode::INVALID_CORE_DATA,
            "Temperature: the yokes of this " + family + " core have no thickness (top " + millimetres(ring.topYoke) +
            ", bottom " + millimetres(ring.bottomYoke) + ")");
    }
    ring.topYokeY = (ring.windowHeight + ring.topYoke) / 2.0;
    ring.bottomYokeY = -(ring.windowHeight + ring.bottomYoke) / 2.0;
    ring.coilRead = false;

    _ringTopology = std::make_shared<const RingTopology>(ring);
}

// ---------------------------------------------------------------------------------------------------------------
// Core nodes and the loss split (spec D3, D4)
// ---------------------------------------------------------------------------------------------------------------

void Temperature::createRingCoreNodes() {
    const auto& ring = *_ringTopology;
    auto core = _magnetic.get_core();
    const auto effective = core.get_processed_description()->get_effective_parameters();
    const double k = getCoreThermalConductivity();

    // One ring carries one flux: a section of area A runs at Ae / A times the engine's flux density, and the core
    // loss density goes as about its 2.5th power, so each node's share is area x path x (Ae / area)^2.5.
    const double ae = effective.get_effective_area();
    double yokePath = (effective.get_effective_length() - ring.legs[0].height - ring.legs[1].height) / 2.0;
    if (!(yokePath > 0)) {
        OM_DEBUG_M("Temperature", "Two-leg core: the effective length is not longer than the two legs, so each yoke's "
                   "loss path is taken as the core width");
        yokePath = ring.coreWidth;
    }
    auto weight = [&](double area, double path) { return area * path * std::pow(ae / area, 2.5); };
    const std::array<double, 2> legWeights = {weight(ring.legs[0].area, ring.legs[0].height),
                                              weight(ring.legs[1].area, ring.legs[1].height)};
    const double topWeight = weight(ring.topYoke * ring.coreDepth, yokePath);
    const double bottomWeight = weight(ring.bottomYoke * ring.coreDepth, yokePath);
    const double total = legWeights[0] + legWeights[1] + topWeight + bottomWeight;

    auto addLeg = [&](size_t rank) {
        const RingLeg& leg = ring.legs[rank];
        ThermalNetworkNode node;
        node.part = ThermalNodePartType::CORE_LATERAL_COLUMN;
        node.name = "Core_Column_" + std::to_string(leg.columnIndex);
        node.temperature = _config.ambientTemperature;
        node.powerDissipation = _config.coreLosses * legWeights[rank] / total;
        node.physicalCoordinates = {leg.axisX, 0, 0};
        node.initializeConcentricCoreQuadrants(leg.width, leg.height, leg.depth, k);
        _nodes.push_back(node);
    };
    auto addYoke = [&](ThermalNodePartType part, const std::string& name, double thickness, double y, double share) {
        ThermalNetworkNode node;
        node.part = part;
        node.name = name;
        node.temperature = _config.ambientTemperature;
        node.powerDissipation = _config.coreLosses * share / total;
        node.physicalCoordinates = {ring.xMid, y, 0};
        node.initializeConcentricCoreQuadrants(ring.coreWidth, thickness, ring.coreDepth, k);
        _nodes.push_back(node);
    };
    // Column 0 first, then the yokes, then the other leg: today's order, so "first top yoke" look-ups still work.
    const size_t firstRank = ring.legs[0].columnIndex == 0 ? 0 : 1;
    addLeg(firstRank);
    addYoke(ThermalNodePartType::CORE_TOP_YOKE, "Core_Top_Yoke", ring.topYoke, ring.topYokeY, topWeight);
    addYoke(ThermalNodePartType::CORE_BOTTOM_YOKE, "Core_Bottom_Yoke", ring.bottomYoke, ring.bottomYokeY, bottomWeight);
    addLeg(1 - firstRank);
}

// ---------------------------------------------------------------------------------------------------------------
// Core links (spec D5.1)
// ---------------------------------------------------------------------------------------------------------------

void Temperature::createRingCoreConnections() {
    const auto& ring = *_ringTopology;
    auto core = _magnetic.get_core();
    const double k = getCoreThermalConductivity();
    const double kAir = gapAirThermalConductivity();
    const bool isPieceAndPlate = core.get_functional_description().get_type() == CoreType::PIECE_AND_PLATE;

    // A spacer conducts through its own plastic: the core's SPACER element nearest the leg, else the default.
    auto spacerConductivity = [&](const RingLeg& leg) {
        std::optional<MAS::CoreGeometricalDescriptionElement> nearest;
        if (auto elements = core.get_geometrical_description()) {
            for (const auto& element : *elements) {
                if (element.get_type() != CoreGeometricalDescriptionElementType::SPACER) continue;
                if (!element.get_coordinates().size()) continue;
                if (!nearest || std::abs(element.get_coordinates()[0] - leg.axisX) <
                                    std::abs(nearest->get_coordinates()[0] - leg.axisX)) {
                    nearest = element;
                }
            }
        }
        InsulationMaterial material;
        if (nearest && nearest->get_insulation_material()) {
            const auto named = nearest->get_insulation_material().value();
            material = std::holds_alternative<std::string>(named) ? find_insulation_material_by_name(std::get<std::string>(named))
                                                                  : InsulationMaterial(std::get<MAS::InsulationMaterial>(named));
        } else {
            OM_DEBUG_M("Temperature", "Two-leg core: the spacer on leg " + std::to_string(leg.columnIndex) +
                       " names no material; it is taken as " + Defaults().defaultSpacerMaterial);
            material = find_insulation_material_by_name(Defaults().defaultSpacerMaterial);
        }
        return resolve_bobbin_material_thermal_conductivity(material).value;
    };

    // The gaps in series with each leg-to-yoke link: [rank][0 = top, 1 = bottom]. A gap in the middle half of a leg
    // sits at that leg's only node, and carries about nothing when both yokes are loaded alike: it is left out.
    std::array<std::array<double, 2>, 2> gapTerm{};
    for (const auto& gap : core.get_functional_description().get_gapping()) {
        if (!gap.get_coordinates()) {
            OM_DEBUG_M("Temperature", "Two-leg core: a gap without coordinates is left out of the thermal network");
            continue;
        }
        const auto coordinates = gap.get_coordinates().value();
        const size_t column = core.find_closest_column_index_by_coordinates(coordinates);
        const size_t rank = ring.legs[0].columnIndex == column ? 0 : 1;
        const RingLeg& leg = ring.legs[rank];
        if (gap.get_type() == GapType::ADDITIVE && isPieceAndPlate) {
            // A spacer of a piece-and-plate core lies between the leg's tip and the plate (the top yoke), whatever y
            // the gapping states for it (MKF places it mid-leg).
            gapTerm[rank][0] += gap.get_length() / (spacerConductivity(leg) * leg.area);
            continue;
        }
        // A spacer of a two-piece set sits at the mating plane, in the middle half, like any mid-leg gap.
        const double offset = coordinates[1];
        if (gap.get_type() == GapType::ADDITIVE || std::abs(offset) <= leg.height / 4.0) {
            OM_DEBUG_M("Temperature", "Two-leg core: a gap of " + millimetres(gap.get_length()) + " in the middle half of leg " +
                       std::to_string(leg.columnIndex) + " is left out of the thermal network");
            continue;
        }
        gapTerm[rank][offset > 0 ? 0 : 1] += gap.get_length() / (kAir * leg.area);
    }

    auto legIndex = [&](const RingLeg& leg) { return legNodeIndex(leg.columnIndex); };
    size_t topIdx = _nodes.size(), bottomIdx = _nodes.size();
    for (size_t i = 0; i < _nodes.size(); ++i) {
        if (_nodes[i].part == ThermalNodePartType::CORE_TOP_YOKE) topIdx = i;
        if (_nodes[i].part == ThermalNodePartType::CORE_BOTTOM_YOKE) bottomIdx = i;
    }
    for (size_t rank = 0; rank < 2; ++rank) {
        const RingLeg& leg = ring.legs[rank];
        for (size_t side = 0; side < 2; ++side) {
            const double thickness = side == 0 ? ring.topYoke : ring.bottomYoke;
            ThermalResistanceElement r;
            r.nodeFromId = legIndex(leg);
            r.quadrantFrom = side == 0 ? ThermalNodeFace::TANGENTIAL_LEFT : ThermalNodeFace::TANGENTIAL_RIGHT;
            r.nodeToId = side == 0 ? topIdx : bottomIdx;
            r.quadrantTo = side == 0 ? ThermalNodeFace::TANGENTIAL_RIGHT : ThermalNodeFace::TANGENTIAL_LEFT;
            r.type = HeatTransferType::CONDUCTION;
            // up the leg into the yoke, then along the yoke to its node, on the node centre lines
            r.resistance = ThermalResistance::calculateConductionResistance(leg.height / 2.0 + thickness / 2.0, k, leg.area) +
                           ThermalResistance::calculateConductionResistance(std::abs(leg.axisX - ring.xMid), k,
                                                                            thickness * ring.coreDepth) +
                           gapTerm[rank][side];
            _resistances.push_back(r);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The core's room-facing surface (spec D5.8)
// ---------------------------------------------------------------------------------------------------------------

void Temperature::addRingCoreExterior(size_t ambientIdx, double h_conv) {
    const auto& ring = *_ringTopology;
    auto addExterior = [&](size_t nodeIdx, ThermalNodeFace face, double area) {
        if (!(area > 0)) return;
        ThermalResistanceElement r;
        r.nodeFromId = nodeIdx;
        r.quadrantFrom = face;
        r.nodeToId = ambientIdx;
        r.quadrantTo = ThermalNodeFace::NONE;
        r.type = _config.includeForcedConvection ? HeatTransferType::FORCED_CONVECTION : HeatTransferType::NATURAL_CONVECTION;
        r.area = area;
        r.resistance = ThermalResistance::calculateConvectionResistance(h_conv, area);
        _resistances.push_back(r);
    };
    size_t topIdx = _nodes.size(), bottomIdx = _nodes.size();
    for (size_t i = 0; i < _nodes.size(); ++i) {
        if (_nodes[i].part == ThermalNodePartType::CORE_TOP_YOKE) topIdx = i;
        if (_nodes[i].part == ThermalNodePartType::CORE_BOTTOM_YOKE) bottomIdx = i;
    }
    const double plate = ring.coreWidth * ring.coreDepth;
    const double rim = 2.0 * (ring.coreWidth + ring.coreDepth);
    addExterior(topIdx, ThermalNodeFace::TANGENTIAL_LEFT, plate);
    addExterior(topIdx, ThermalNodeFace::RADIAL_OUTER, rim * ring.topYoke);
    addExterior(bottomIdx, ThermalNodeFace::TANGENTIAL_RIGHT, plate);
    addExterior(bottomIdx, ThermalNodeFace::RADIAL_OUTER, rim * ring.bottomYoke);

    // The film of the former's wall in series with its convection, frozen at the solver's first guess: the solver
    // recomputes a convection resistor from its film and area alone, so a series term can only ride in the area.
    auto frozenFilm = [&](const RingFormer& former) {
        const double ambient = _config.ambientTemperature;
        const double t0 = ambient + ThermalDefaults::kConvection_InitialDeltaT;
        const double height = _magnetic.get_core().get_processed_description()->get_height();
        double h0 = ThermalResistance::calculateNaturalConvectionCoefficient(t0, ambient, height, SurfaceOrientation::VERTICAL);
        double velocity = -1;
        if (_config.masCooling && CoolingUtils::isForcedConvection(_config.masCooling.value()) &&
            _config.masCooling->get_velocity()) {
            velocity = 0;
            for (double component : _config.masCooling->get_velocity().value()) velocity += component * component;
            velocity = std::sqrt(velocity);
        } else if (_config.includeForcedConvection) {
            velocity = _config.airVelocity;
        }
        if (velocity >= 0) {
            h0 = CoolingUtils::calculateMixedConvectionCoefficient(
                h0, ThermalResistance::calculateForcedConvectionCoefficient(velocity, height, t0));
        }
        if (_config.includeRadiation) {
            h0 += ThermalResistance::calculateRadiationCoefficient(t0, ambient, _config.surfaceEmissivity);
        }
        if (!(former.wallThickness > 0)) return 1.0;
        return 1.0 / (1.0 + h0 * former.wallThickness / ring.plasticConductivity);
    };

    // A leg shows the room its outer face and both ends. Under its coil the coil covers it; a former's wall past the
    // coil puts the wall in series; past the former the ferrite is bare.
    for (const RingLeg& leg : ring.legs) {
        const double roomRim = leg.shape == ColumnShape::ROUND ? std::numbers::pi * leg.width / 2.0 : leg.depth + 2.0 * leg.width;
        const size_t idx = legNodeIndex(leg.columnIndex);
        if (!ring.coilRead || !leg.former) {
            addExterior(idx, ThermalNodeFace::RADIAL_OUTER, roomRim * ring.windowHeight);
            continue;
        }
        double coilLow = 0, coilHigh = 0;
        bool hasCoil = false;
        for (const auto& node : _nodes) {
            if (node.part != ThermalNodePartType::TURN && node.part != ThermalNodePartType::INSULATION_LAYER) continue;
            if (!node.woundColumnIndex || node.woundColumnIndex.value() != leg.columnIndex) continue;
            const double low = node.physicalCoordinates[1] - node.dimensions.height / 2.0;
            const double high = node.physicalCoordinates[1] + node.dimensions.height / 2.0;
            coilLow = hasCoil ? std::min(coilLow, low) : low;
            coilHigh = hasCoil ? std::max(coilHigh, high) : high;
            hasCoil = true;
        }
        const RingFormer& former = leg.former.value();
        const double formerSpan = std::min(former.topY - former.bottomY + 2.0 * former.flangeThickness, ring.windowHeight);
        const double coilSpan = hasCoil ? std::min(coilHigh - coilLow, formerSpan) : 0.0;
        addExterior(idx, ThermalNodeFace::RADIAL_OUTER, (formerSpan - coilSpan) * roomRim * frozenFilm(former));
        addExterior(idx, ThermalNodeFace::RADIAL_OUTER, (ring.windowHeight - formerSpan) * roomRim);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The window share of a face (spec D5.4)
// ---------------------------------------------------------------------------------------------------------------

double Temperature::ringWindowShare(const ThermalNetworkNode& node, ThermalNodeFace face) const {
    const auto& ring = *_ringTopology;
    if (!node.woundColumnIndex) {
        throw std::logic_error("Temperature::ringWindowShare: " + node.name + " carries no leg");
    }
    const RingLeg* leg = nullptr;
    for (const auto& candidate : ring.legs) {
        if (candidate.columnIndex == node.woundColumnIndex.value()) leg = &candidate;
    }
    if (!leg || !leg->former) {
        throw std::logic_error("Temperature::ringWindowShare: " + node.name + " names a leg with no former");
    }
    const RingFormer& former = leg->former.value();
    const ColumnShape shape = former.shape == ColumnShape::ROUND ? ColumnShape::ROUND : ColumnShape::RECTANGULAR;
    auto wrap = [&](double radius) {
        const double length = ThermalNetworkNode::computeTurnLengthAtRadius(radius, shape, former.halfWidth, former.halfDepth);
        if (!(length > 0)) {
            throw std::runtime_error("Temperature::ringWindowShare: the wrap of " + node.name + " has no length");
        }
        return length;
    };
    const double radius = std::abs(node.physicalCoordinates[0] - leg->axisX);
    if (face == ThermalNodeFace::TANGENTIAL_LEFT || face == ThermalNodeFace::TANGENTIAL_RIGHT) {
        // An end face looks up at the yoke: the part of its wrap under the yokes' footprint faces the window.
        const double inside = wrapLengthInside(radius, shape, former.halfWidth, former.halfDepth,
                                               ring.planMinX - leg->axisX, ring.planMaxX - leg->axisX,
                                               -ring.coreDepth / 2.0, ring.coreDepth / 2.0);
        return inside / wrap(radius);
    }
    if (shape == ColumnShape::ROUND) {
        return 0.25;
    }
    // A radial face looks sideways: only the window-side straight run inside the core's depth faces the window. The
    // face away from the leg's axis sits at r + width / 2; on the higher-x leg that face is RADIAL_INNER.
    double faceRadius = radius;
    if (face == ThermalNodeFace::RADIAL_INNER || face == ThermalNodeFace::RADIAL_OUTER) {
        const bool isAway = (face == ThermalNodeFace::RADIAL_OUTER) == (leg->sign > 0);
        faceRadius = radius + (isAway ? 1.0 : -1.0) * node.dimensions.width / 2.0;
    }
    return std::min(2.0 * former.halfDepth, ring.coreDepth) / wrap(faceRadius);
}

}  // namespace OpenMagnetics
