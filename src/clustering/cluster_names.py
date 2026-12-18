"""
Descriptive names for the selected hotel-booking clusters.

Names are organized by:
1. Feature representation
2. Clustering algorithm
3. Cluster ID
"""

CLUSTER_NAMES = {

    # =====================================================
    # 1. SELECTED 4 FEATURES
    # LeadTime, TotalNights, TotalGuests, ADR
    # =====================================================

    "selected_4": {

        "kmeans": {
            0: "Advance-Planned 3-Night Two-Guest Stays",
            1: "Short-Notice One-Night Two-Guest Stays",
            2: "Planned Solo 3-Night Stays",
            3: "Last-Minute Solo One-Night Stays",
        },

        "gmm": {
            0: "Advance-Planned 3-Night Two-Guest Stays",
            1: "Short-Notice One-Night Two-Guest Stays",
            2: "Same-Day One-Night Two-Guest Stays",
        },

        "agglomerative": {
            0: "Short-Notice One-Night Two-Guest Stays",
            1: "Advance-Planned 3-Night Two-Guest Stays",
            2: "Last-Minute Solo One-Night Stays",
            3: "Planned Solo 3-Night Stays",
        },
    },


    # =====================================================
    # 2. SEASONAL TIMING
    # LeadTime + Booking Month + Arrival Month
    # =====================================================

    "seasonal_timing": {

        "kmeans": {
            0: "January Bookers - March Arrival Peak",
            1: "August Bookers - September Arrival Peak",
            2: "February Bookers - August Arrival Peak (Long Lead)",
            3: "May Bookers - June Arrival Peak",
            4: "October Bookers - December Arrival Peak",
            5: "October Bookers - May Arrival Peak (Long Lead)",
        },

        "gmm": {
            0: "January Bookers - April Arrival Peak",
            1: "May Bookers - June Arrival Peak",
            2: "November Bookers - December Arrival Peak",
            3: "April Bookers - October Arrival Peak (Long Lead)",
            4: "February Bookers - July Arrival Peak",
            5: "April Bookers - May Arrival Peak",
            6: "August Bookers - October Arrival Peak",
            7: "January Bookers - March Arrival Peak",
            8: "October Bookers - May Arrival Peak (Long Lead)",
        },

        "agglomerative": {
            0: "August Bookers - October Arrival Peak",
            1: "May Bookers - June Arrival Peak",
            2: "February Bookers - August Arrival Peak (Long Lead)",
            3: "January Bookers - March Arrival Peak",
            4: "October Bookers - May Arrival Peak (Long Lead)",
            5: "January Bookers - April Arrival Peak",
        },
    },


    # =====================================================
    # 3. CUSTOMER PROFILE
    # Customer and booking characteristics
    # =====================================================

    "customer_profile": {

        "kmeans": {
            0: "Short-Notice One-Night Two-Guest Bookings",
            1: "Higher-Value Three-Guest Stays",
            2: "Advance-Planned Standard Two-Guest Stays",
        },

        "gmm": {
            0: "Advance-Planned Standard Two-Guest Stays",
            1: "Short-Notice One-Night Two-Guest Bookings",
            2: "Higher-Value Three-Guest Stays",
        },

        "agglomerative": {
            0: "Advance-Planned Standard Two-Guest Stays",
            1: "Advance-Planned Four-Night Two-Guest Stays",
            2: "Last-Minute One-Night Two-Guest Stays",
            3: "Higher-Value Three-Guest Stays with More Children",
        },
    },


    # =====================================================
    # 4. MIXED 48 FEATURES
    # Broader numerical, binary and categorical profile
    # =====================================================

    "mixed_48": {

        "kmeans": {
            0: "Higher-Value Larger-Party Stays",
            1: "Advance-Planned Standard Two-Guest Stays",
            2: "Short-Notice One-Night Two-Guest Stays",
        },

        "gmm": {
            0: "Short-Notice One-Night Two-Guest Stays",
            1: "Advance-Planned Standard Two-Guest Stays",
            2: "Higher-Value Larger-Party Stays",
        },

        "agglomerative": {
            0: "Higher-Value Larger-Party Stays",
            1: "Advance-Planned Standard Two-Guest Stays",
            2: "Short-Notice One-Night Two-Guest Stays",
        },
    },
}


def get_cluster_name(representation, algorithm, cluster_id):
    """Return a descriptive name for a cluster."""

    representation = str(representation).lower()
    algorithm = str(algorithm).lower()
    cluster_id = int(cluster_id)

    return (
        CLUSTER_NAMES
        .get(representation, {})
        .get(algorithm, {})
        .get(cluster_id, f"Unknown Cluster {cluster_id}")
    )
