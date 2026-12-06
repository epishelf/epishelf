"""Published training recipes that mix several datasets, as records of where their data came from: which catalog
releases correspond to each input, and how closely. See docs/recipes/."""

from ..model import Recipe
from . import molmoact2, molmobot, vlact

recipes = {module.RECIPE.key: module.RECIPE for module in (vlact, molmoact2, molmobot)}

__all__ = ["Recipe", "recipes"]
