## Google Earth Web User Guide

### 1) Get Started

To get started with Google Earth, open [Google Earth Web](https://earth.google.com/web/) from your web browser. Google Earth provides options to upload locally stored KML/GeoJson files. Navigate to 'File' and select 'Import file'. Upload the candidate polygons that were previously drawn and exported in the Python notebook for your region of interest (See [notebook](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/01_draw.ipynb) on how to draw and export polygons). Optionally, change the layer settings of the candidate polygons for better visibility.

![](ge%20tutorial/tutorial_1.png) 
![](ge%20tutorial/tutorial_2.png)
![](ge%20tutorial/tutorial_3.png)

### 2) Select satellite imagery

Once the polygons are uploaded, Google Earth will display a layer of these polygons. Next, select the year of satellite imagery using the toggle at the top of the map.

![](ge%20tutorial/tutorial_4.png)

### 3) Draw polygons for the class of interest

Once the year is selected, navigate to "Add path or polygon" icon to create polygons for the class of interest. After drawing each polygon, edit the title as **class0** or **class1** and select 'Save to project' to save the polygons. Repeat the process to draw polygons across other candidate polygons and save.

![](ge%20tutorial/tutorial_5.png) ![](ge%20tutorial/tutorial_6.png)

### 4) Export polygons

Once all polygons are drawn and saved, go to the options in the left pane and select "Export as KML file" to save the polygons to your local folder. These will then be used to train the classifier (See [notebook](https://github.com/dime-worldbank/smallholder-farm-detection/blob/main/02_train.ipynb).

![](ge%20tutorial/tutorial_7.png)
