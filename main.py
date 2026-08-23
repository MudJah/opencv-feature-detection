

import cv2
import numpy as np

print("Program Started")

# ============================================
# 1. Read Images
# ============================================

reference = cv2.imread("images/reference.png")
query = cv2.imread("images/query.png")

if reference is None:
    print("Error: reference image not found")
    exit()

if query is None:
    print("Error: query image not found")
    exit()

# ============================================
# 2. Convert Images to Gray
# ============================================

gray_reference = cv2.cvtColor(
    reference,
    cv2.COLOR_BGR2GRAY
)

gray_query = cv2.cvtColor(
    query,
    cv2.COLOR_BGR2GRAY
)

# ============================================
# 3. Create ORB Detector
# ============================================

orb = cv2.ORB_create(
    nfeatures=1000,
    fastThreshold=10
)

# ============================================
# 4. Detect Features + Descriptors
# ============================================

keypoints_reference, descriptors_reference = (
    orb.detectAndCompute(
        gray_reference,
        None
    )
)

keypoints_query, descriptors_query = (
    orb.detectAndCompute(
        gray_query,
        None
    )
)

print(
    "Reference Keypoints:",
    len(keypoints_reference)
)

print(
    "Query Keypoints:",
    len(keypoints_query)
)

print(
    "Reference Descriptor Shape:",
    descriptors_reference.shape
)

print(
    "Query Descriptor Shape:",
    descriptors_query.shape
)

# ============================================
# 5. Feature Matching
# ============================================

matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING
)

matches = matcher.knnMatch(
    descriptors_reference,
    descriptors_query,
    k=2
)

# ============================================
# 6. Lowe Ratio Test
# ============================================

good_matches = []

for match_pair in matches:

    # Sometimes KNN returns less than 2 matches
    if len(match_pair) < 2:
        continue

    best_match, second_best_match = match_pair

    if best_match.distance < 0.75 * second_best_match.distance:
        good_matches.append(best_match)

print(
    "Total KNN Matches:",
    len(matches)
)

print(
    "Good Matches:",
    len(good_matches)
)

# ============================================
# 7. Homography + RANSAC
# ============================================

inlier_matches = []

# Copy query image
query_with_polygon = query.copy()

if len(good_matches) >= 4:

    # ----------------------------------------
    # Points from Reference Image
    # ----------------------------------------

    src_points = np.float32([
        keypoints_reference[m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    # ----------------------------------------
    # Corresponding Points from Query Image
    # ----------------------------------------

    dst_points = np.float32([
        keypoints_query[m.trainIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    # ----------------------------------------
    # Calculate Homography
    # ----------------------------------------

    homography, mask = cv2.findHomography(
        src_points,
        dst_points,
        cv2.RANSAC,
        5.0
    )

    # ----------------------------------------
    # Check Homography
    # ----------------------------------------

    if homography is not None and mask is not None:

        # ------------------------------------
        # Keep RANSAC Inlier Matches
        # ------------------------------------

        inlier_matches = [
            match
            for match, keep in zip(
                good_matches,
                mask.ravel()
            )
            if keep
        ]

        print(
            "RANSAC Inlier Matches:",
            len(inlier_matches)
        )

        # ====================================
        # 8. Reference Image Corners
        # ====================================

        h, w = reference.shape[:2]

        reference_corners = np.float32([
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1]
        ]).reshape(-1, 1, 2)

        # ====================================
        # 9. Transform Reference Corners
        # ====================================

        transformed_corners = cv2.perspectiveTransform(
            reference_corners,
            homography
        )

        # ------------------------------------
        # Print transformed corners
        # ------------------------------------

        print("\nTransformed Corners:")

        for point in transformed_corners:
            x, y = point[0]
            print(
                f"X: {x:.2f}, Y: {y:.2f}"
            )

        # ====================================
        # 10. Convert Corners to Integer
        # ====================================

        polygon = np.int32(
            transformed_corners
        )

        # ====================================
        # 11. Draw Green Polygon
        # ====================================

        cv2.polylines(
            query_with_polygon,
            [polygon],
            isClosed=True,
            color=(0, 255, 0),
            thickness=5,
            lineType=cv2.LINE_AA
        )

        # ====================================
        # 12. Draw Individual Polygon Lines
        # ====================================
        # This makes each of the 4 sides explicit.

        for i in range(4):

            start_point = tuple(
                polygon[i][0]
            )

            end_point = tuple(
                polygon[(i + 1) % 4][0]
            )

            cv2.line(
                query_with_polygon,
                start_point,
                end_point,
                (0, 255, 0),
                5,
                cv2.LINE_AA
            )

        # ====================================
        # 13. Draw Corner Points
        # ====================================

        for point in polygon:

            x, y = point[0]

            cv2.circle(
                query_with_polygon,
                (x, y),
                8,
                (0, 0, 255),
                -1
            )

        # ====================================
        # 14. Add Detection Text
        # ====================================

        cv2.putText(
            query_with_polygon,
            "Object Detected",
            (50, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )

    else:

        print(
            "Homography calculation failed."
        )

else:

    print(
        "Not enough matches for Homography."
    )

# ============================================
# 15. Draw RANSAC Matches
# ============================================

result = cv2.drawMatches(
    reference,
    keypoints_reference,
    query,
    keypoints_query,
    inlier_matches,
    None,
    flags=2
)

# ============================================
# 16. Resize Feature Matching Result
# ============================================

max_width = 1400

if result.shape[1] > max_width:

    scale = max_width / result.shape[1]

    new_width = int(
        result.shape[1] * scale
    )

    new_height = int(
        result.shape[0] * scale
    )

    result = cv2.resize(
        result,
        (new_width, new_height)
    )

# ============================================
# 17. Resize Detection Result
# ============================================

if query_with_polygon.shape[1] > max_width:

    scale = max_width / query_with_polygon.shape[1]

    new_width = int(
        query_with_polygon.shape[1] * scale
    )

    new_height = int(
        query_with_polygon.shape[0] * scale
    )

    query_with_polygon = cv2.resize(
        query_with_polygon,
        (new_width, new_height)
    )

# ============================================
# 18. Show Feature Matching
# ============================================

cv2.imshow(
    "Feature Matching",
    result
)

# ============================================
# 19. Show Object Detection
# ============================================

cv2.imshow(
    "Detected Object",
    query_with_polygon
)

# ============================================
# 20. Wait + Close
# ============================================

cv2.waitKey(0)

cv2.destroyAllWindows()