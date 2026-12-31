# \# Member 2 - U-Net Segmentation Report

# 

# \## 1. Objective

# 

# Prepare and evaluate segmentation masks for optic cup and optic disc segmentation using a U-Net model.

# 

# \## 2. Dataset

# 

# REFUGE2 dataset:

# 

# \- Training masks: 400

# \- Validation masks: 400

# \- Testing masks: 400

# \- \*\*Total masks verified: 1,200\*\*

# 

# \## 3. Preprocessing

# 

# \- Images resized to 256 × 256 pixels.

# \- Segmentation masks resized using nearest-neighbour interpolation to preserve categorical labels.

# \- Masks converted into three classes:

# &#x20; - Class 0: Optic cup

# &#x20; - Class 1: Optic disc rim

# &#x20; - Class 2: Background

# 

# \## 4. Mask Verification

# 

# | Split | Total masks | Invalid masks |

# |---|---:|---:|

# | Train | 400 | 0 |

# | Validation | 400 | 0 |

# | Test | 400 | 0 |

# | \*\*Total\*\* | \*\*1,200\*\* | \*\*0\*\* |

# 

# All masks passed basic label-format verification.

# 

# \## 5. U-Net Model

# 

# \*\*Model:\*\* `models/unet\_refuge\_improved.keras`

# 

# \- Input size: 256 × 256 RGB images.

# \- Output: Three segmentation classes.

# \- Model evaluated using Dice coefficient.

# 

# \## 6. Validation Results

# 

# The model was evaluated on 400 validation images.

# 

# | Metric | Dice Score |

# |---|---:|

# | Optic Cup Dice | 0.6727 |

# | Full Optic Disc Dice | 0.7935 |

# | \*\*Mean Dice\*\* | \*\*0.7331\*\* |

# 

# The full optic disc score combines the optic cup and optic disc rim regions.

# 

# \## 7. Conclusion

# 

# The improved U-Net model completed validation on the REFUGE2 validation split, achieving a mean Dice score of \*\*0.7331\*\*.

# 

# All 1,200 segmentation masks passed basic label-format verification across the training, validation and testing splits.

# 

# \*\*Note:\*\* These are experimental segmentation results and do not establish clinical diagnostic performance.

