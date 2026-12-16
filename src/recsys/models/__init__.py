from collections.abc import Callable

from recsys.models.als import ALS
from recsys.models.base import Recommender
from recsys.models.popular import Popular, RecentPopular
from recsys.models.two_tower import TwoTower

REGISTRY: dict[str, Callable[[], Recommender]] = {
    "popular": Popular,
    "recent_popular": RecentPopular,
    "als": ALS,
    "two_tower": TwoTower,
}
