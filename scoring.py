{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": [],
      "authorship_tag": "ABX9TyNTrhP4dW8Je+jCrq4V2lsl",
      "include_colab_link": true
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "view-in-github",
        "colab_type": "text"
      },
      "source": [
        "<a href=\"https://colab.research.google.com/github/vosinski/SET-Python-Hackathon-2026/blob/main/scoring.py\" target=\"_parent\"><img src=\"https://colab.research.google.com/assets/colab-badge.svg\" alt=\"Open In Colab\"/></a>"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {
        "id": "1FP7UEodJW8a"
      },
      "outputs": [],
      "source": [
        "\"\"\"City Pulse Lab: параметри та функції оцінювання локацій.\n",
        "\n",
        "Вхід: чисті таблиці data = {\"parks\", \"subway\", \"restaurants\", \"population\"} (після очищення).\n",
        "    features = compute_features(data, PARAMS)\n",
        "    scored_parks = score_parks(features, PARAMS)\n",
        "\"\"\"\n",
        "import copy\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "from sklearn.neighbors import BallTree"
      ]
    }
  ]
}