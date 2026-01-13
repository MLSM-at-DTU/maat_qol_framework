#!python
"""
MAAT environment rendering module. It contains rendering functions for the world environment.
"""
from __future__ import annotations

# General imports
import numpy as np
import branca.colormap as cm
import folium
import geopandas as gpd
import matplotlib
import pandas as pd
from shapely.geometry import Point
from shapely.ops import transform
from pyproj import Transformer

# Local imports
import maat.transport as transport
from maat.config import *


class Render:
    """
    A class to handle rendering of the world environment.
    This class is responsible for visualizing the state of the world.
    
    Attributes:
        world (world.BasicEnvironment): The world environment to render.
    """

    def __init__(self, 
            world: "world.BasicEnvironment"):
        """
        Initialize a Render object.
        
        Args:
            world (world.BasicEnvironment): The world environment to render.
        """

        self.world = world

    def render_ansi(
            self: object):
        """
        Renders the current state as text, suitable for console output.
        """
        observation = self.world._get_obs()
        info = self.world._get_info()

        print("#", "="*76, "#")
        ordered_dict = sorted(info.items())
        for key, value in ordered_dict:
            print(key, ":", value)
        print()

    def render_transport_direct_infrastructure(
            self: object,
            map_render: folium.Map):
        """
        Plot direct infrastructure impacts per zone.
        
        Args:
            map_render (folium.Map): The folium map to render the direct infrastructure impacts on.
        
        Returns:
            folium.Map: The updated folium map with the direct infrastructure impacts rendered.
        """

        folium.Choropleth(
            geo_data=self.world.taz.set_index("zoneid"),
            data=self.world.taz,
            columns=["zoneid", "transport_direct_infrastructure"],
            key_on="feature.id",
            fill_color="YlOrRd",
            fill_opacity=0.5,
            line_opacity=0.2,
            highlight=True,
            legend_name="Transport_Direct_InfrasTructure",
            name="Transport_Direct_Infrastructure",
            show=False,
        ).add_to(map_render)

        return map_render
    
    def render_transport_travel_delays(
            self: object,
            map_render: folium.Map):
        """
        Plot indirect impacts of travel delays per zone.
        
        Args:
            map_render (folium.Map): The folium map to render the travel delays on.
        
        Returns:
            folium.Map: The updated folium map with the travel delays rendered.
        """

        folium.Choropleth(
            geo_data=self.world.taz.set_index("zoneid"),
            data=self.world.taz,
            columns=["zoneid", "transport_indirect_delays"],
            key_on="feature.id",
            fill_color="YlOrRd",
            fill_opacity=0.5,
            line_opacity=0.2,
            highlight=True,
            legend_name="Transport_Indirect_Delays",
            name="Transport_Indirect_Delays",
            show=False,
        ).add_to(map_render)

        return map_render

    def render_transport_no_travel(
            self: object,
            map_render: folium.Map):
        """
        Plot indirect impacts of not traveling per zone.
        
        Args:
            map_render (folium.Map): The folium map to render the no travel impacts on.
        
        Returns:
            folium.Map: The updated folium map with the no travel impacts rendered.
        """

        folium.Choropleth(
            geo_data=self.world.taz.set_index("zoneid"),
            data=self.world.taz,
            columns=["zoneid", "transport_indirect_notravel"],
            key_on="feature.id",
            fill_color="YlOrRd",
            fill_opacity=0.5,
            line_opacity=0.2,
            highlight=True,
            legend_name="Transport_Indirect_NoTravel",
            name="Transport_Indirect_NoTravel",
            show=False,
        ).add_to(map_render)

        return map_render
    
    def render_action_direct_cost(
            self: object,
            map_render: folium.Map):
        """
        Plot action direct costs per zone.
        
        Args:
            map_render (folium.Map): The folium map to render the action direct costs on.
        
        Returns:
            folium.Map: The updated folium map with the action direct costs rendered.
        """

        folium.Choropleth(
            geo_data=self.world.taz.set_index("zoneid"),
            data=self.world.taz,
            columns=["zoneid", "actions_direct_cost"],
            key_on="feature.id",
            fill_color="YlOrRd",
            fill_opacity=0.5,
            line_opacity=0.2,
            highlight=True,
            legend_name="Actions_Direct_Cost",
            name="Actions_Direct_Cost",
            show=False,
        ).add_to(map_render)

        return map_render
    
    def render_action_maintenance_cost(
            self: object,
            map_render: folium.Map):
        """
        Plot action maintenance costs per zone.
        
        Args:
            map_render (folium.Map): The folium map to render the action maintenance costs on.
            
        Returns:
            folium.Map: The updated folium map with the action maintenance costs rendered.
            """

        folium.Choropleth(
            geo_data=self.world.taz.set_index("zoneid"),
            data=self.world.taz,
            columns=["zoneid", "actions_maintenance_cost"],
            key_on="feature.id",
            fill_color="YlOrRd",
            fill_opacity=0.5,
            line_opacity=0.2,
            highlight=True,
            legend_name="Actions_Maintenance_Cost",
            name="Actions_Maintenance_Cost",
            show=False,
        ).add_to(map_render)

        return map_render

    def render_transport_networks(
            self: object,
            map_render: folium.Map):
        """
        Plot the transport network for all transport modes.

        Args:
            map_render (folium.Map): The folium map to render the transport networks on.

        Returns:
            folium.Map: The updated folium map with the transport networks rendered.

        Raises:
            ValueError: If the transport network type is not :attr:`transport.TransportNetworkType.FULL`.
        """

        for transport_mode in self.world.transport_modes:

            # Create a feature group for the network
            network_layer = folium.FeatureGroup(name=str(transport_mode) + "_Network", 
                                                legend_name=str(transport_mode) + " Transport Network",
                                                show=False)
            
            # Draw TAZ
            for zone in self.world.taz_zones_ids:
                folium.GeoJson(
                    self.world.taz[self.world.taz['zoneid'] == zone]['geometry'],
                    opacity=.2,
                    fill_opacity=.1,
                    ).add_to(network_layer)

            if self.world.transport_network_type == transport.TransportNetworkType.SIMPLIFIED:
                #raise ValueError("Network plot not implemented for simplified network.")
                pass

            elif self.world.transport_network_type == transport.TransportNetworkType.FULL:
                # Get colormap
                cmap = matplotlib.colormaps["Wistia"]

                # Get transport network
                transport_network = self.world.model_transp.transport_network

                # Extract node coordinates
                node_coords = {v.index: (v['geometry_4326'].x, v['geometry_4326'].y) for v in transport_network[str(transport_mode)].vs}

                # Extract edges
                edges = [(e.source, e.target, e["travel_time"], e["travel_time_baseline"], e["water_depth"], e["water_depth_modifier"], e["length"], e["speed_kph"], e["region_id"]) for e in transport_network[str(transport_mode)].es]

                # Add edges to the folium map
                for edge in edges:
                    perc_diff = ((edge[2] - edge[3]) / edge[3]) * 100
                    color = "red" if perc_diff == np.inf else "black" if perc_diff == 0 else matplotlib.colors.rgb2hex(cmap((np.clip(perc_diff, 0, 200) / 200) * 255))

                    folium.PolyLine(
                        locations=[node_coords[edge[0]][::-1], node_coords[edge[1]][::-1]],
                        color="black",
                        weight=5,
                        opacity=0.7,
                        popup=f"Time: {edge[2]} s<br>" +
                               f"Time_base: {edge[3]} s<br>" +
                               f"%: {perc_diff:.2f}<br>" + 
                               f"Depth: {edge[4]:.3f}<br>" + 
                               f"Modifier: {edge[5]:.3f}<br>" + 
                               f"Length: {edge[6]:.3f}<br>" +
                               f"Speed: {edge[7]:.3f}<br>" +
                               f"Region: {edge[8]:.3f}<br>"
                    ).add_to(network_layer)

                # Add nodes to the folium map
                for node, coord in node_coords.items():
                    folium.CircleMarker(
                        location=coord[::-1],
                        radius=1,
                        color='black',
                        fill=True,
                        fill_color='black',
                        fill_opacity=.01
                    ).add_to(network_layer)

            else:
                raise ValueError("Transport network type rendering not defined.")

            network_layer.add_to(map_render);

        return map_render

    def render_quality_of_life_index(
            self: object,
            map_render: folium.Map,
            standardized: bool = False):
        """
        Plot quality of life index per zone.
        
        Args:
            map_render (folium.Map): The folium map to render the quality of life index on.
        
        Returns:
            folium.Map: The updated folium map with the quality of life index rendered.
        """

        # Create a colormap for the quality of life
        if standardized:
            colormap = cm.linear.RdYlGn_09.scale(-3, 3)
        else:
            # Assuming the index is between 0 and 5
            colormap = cm.linear.RdYlGn_09.scale(0, 5)
        colormap.caption = "Quality of Life Index"
        colormap.add_to(map_render)

        for transport_mode in self.world.transport_modes:
            var = f"qol_index_{str(transport_mode)}"

            # Create a layer to hold the mode's quality of life
            qol_layer = folium.FeatureGroup(name=f"QualityOfLife_{str(transport_mode)}", 
                                            legend_name=f"Quality of Life: {str(transport_mode)}",
                                            show=False)
            
            # Add the polygons to the map
            for _, row in self.world.taz.dropna(subset=[var]).to_crs(CRS_4326).iterrows():
                folium.GeoJson(
                    row['geometry'],
                    style_function=lambda feature, color=colormap(row[var]): {
                        'fillColor': color,
                        'color': color,
                        'weight': 1,
                        'fillOpacity': 0.5,
                        'line_opacity': 0.2,
                        'highlight': True,
                        'show': False,
                    },
                    tooltip=f"QOL Index: {row[var]:.2f}" if not pd.isna(row[var]) else "No Data"
                ).add_to(qol_layer)

            qol_layer.add_to(map_render);

        return map_render
        
    def render_fgt_cumulative_taz(
            self: object,
            map_render: folium.Map):
        """
        Plot FGT cumulative index per zone.
        Args:
            map_render (folium.Map): The folium map to render the FGT cumulative index
        Returns:
            folium.Map: The updated folium map with the FGT cumulative index rendered.
        """

        # Define the column to use
        var = 'wellbeing_FGT_cumulative'

        # Create a colormap for the FGT cumulative index
        min_val = self.world.taz[var].min()
        max_val = self.world.taz[var].max()
        colormap = cm.linear.OrRd_09.scale(min_val, max_val)
        colormap.caption = "FGT Cumulative Index"
        colormap.add_to(map_render)

        # Create a layer to hold the FGT cumulative index
        fgt_layer = folium.FeatureGroup(name="FGT_cumulative", 
                                        legend_name="FGT_cumulative",
                                        show=False)
        
        # Add the polygons to the map
        for _, row in self.world.taz.dropna(subset=[var]).to_crs(CRS_4326).iterrows():
            folium.GeoJson(
                row['geometry'],
                style_function=lambda feature, color=colormap(row[var]): {
                    'fillColor': color,
                    'color': color,
                    'weight': 1,
                    'fillOpacity': 0.5,
                    'line_opacity': 0.2,
                },
                tooltip=f"FGT Cumulative: {row[var]:.2f}" if not pd.isna(row[var]) else "No Data"
            ).add_to(fgt_layer)

        fgt_layer.add_to(map_render)

        return map_render
    
    def render_fgt_gravity_taz(
        self: object,
        map_render: folium.Map):
        """
        Plot FGT cumulative index per zone.
        Args:
            map_render (folium.Map): The folium map to render the FGT cumulative index
        Returns:
            folium.Map: The updated folium map with the FGT cumulative index rendered.
        """

        # Define the column to use
        var = 'wellbeing_FGT_gravity'

        # Create a colormap for the FGT cumulative index
        min_val = self.world.taz[var].min()
        max_val = self.world.taz[var].max()
        colormap = cm.linear.OrRd_09.scale(min_val, max_val)
        colormap.caption = "FGT Gravity Index"
        colormap.add_to(map_render)

        # Create a layer to hold the FGT cumulative index
        fgt_layer = folium.FeatureGroup(name="FGT_gravity", 
                                        legend_name="FGT_gravity",
                                        show=False)
        
        # Add the polygons to the map
        for _, row in self.world.taz.dropna(subset=[var]).to_crs(CRS_4326).iterrows():
            folium.GeoJson(
                row['geometry'],
                style_function=lambda feature, color=colormap(row[var]): {
                    'fillColor': color,
                    'color': color,
                    'weight': 1,
                    'fillOpacity': 0.5,
                    'line_opacity': 0.2,
                },
                tooltip=f"FGT Gravity: {row[var]:.2f}" if not pd.isna(row[var]) else "No Data"
            ).add_to(fgt_layer)

        fgt_layer.add_to(map_render)

        return map_render
    
    def render_taz_pop(
            self: object,
            map_render: folium.Map
    ):

        # Render choropleth
        folium.Choropleth(
            data = self.world.taz,
            geo_data = self.world.taz.to_crs(CRS_4326).set_index("zoneid"),
            columns = ["zoneid", "taz_total_pop"],
            key_on="feature.id",
            fill_color = "YlOrRd",
            fill_opacity = 0.5,
            line_opacity = 0.2,
            highlight = True,
            legend_name = "Population (TAZ)",
            name = "TAZ_pop",
            show = False).add_to(map_render)

        return map_render

    def render_gnn_structure(
            self: object,
            map_render: folium.Map):
        """
        Plot reinforcement learning GNN structure on the map.

        Args:
            map_render (folium.Map): The folium map to render the GNN structure on.
        
        Returns:
            folium.Map: The updated folium map with the GNN structure rendered.
        """
        
        # Create layer
        gnn_layer = folium.FeatureGroup(name="RL GNN", 
                                        legend_name="RL GNN",
                                        show=False)

        folium.GeoJson(
            self.world.taz[['zoneid', 'geometry']].to_crs("EPSG:4326"),  # ensure correct CRS
            name="TAZ Zones",
            style_function=lambda feature: {
                'fillColor': '#808080',
                'color': 'black',
                'weight': 1,
                'fillOpacity': 0.15,
            },
            tooltip=folium.GeoJsonTooltip(fields=["zoneid"], aliases=["Zone ID:"]),
        ).add_to(gnn_layer)

        # 2. Add zone ID labels at centroid positions
        for _, row in self.world.taz.iterrows():
            lon, lat = row["centroid_4326"]  # already stored during `define_taz()`
            folium.Marker(
                location=(lat, lon),
                icon=folium.DivIcon(
                    html=f"""<div style="font-size:10pt; color:black;">{row['zoneid']}</div>"""
                ),
            ).add_to(gnn_layer)

       
        edge_index = np.array(self.world.edge_index, dtype=np.int64).T
        
        for src, dst in edge_index:
            src_zoneid = self.world.taz_zones_ids[src]
            dst_zoneid = self.world.taz_zones_ids[dst]
 
            src_coord = self.world.taz[self.world.taz.zoneid == src_zoneid]["centroid_4326"].values[0]
            dst_coord = self.world.taz[self.world.taz.zoneid == dst_zoneid]["centroid_4326"].values[0]
    
            folium.PolyLine(
                locations=[(src_coord[1], src_coord[0]), (dst_coord[1], dst_coord[0])],
                color="blue",
                weight=2,
                opacity=0.7
            ).add_to(gnn_layer)

        # 6. Add layer to the map   
        gnn_layer.add_to(map_render);
    
        return map_render

    def render_modifiers(
            self: object,
            map_render: folium.Map):
        
        """
        Plot modifiers on the map.
        Args:
            map_render (folium.Map): The folium map to render the modifiers on.
        Returns:
            folium.Map: The updated folium map with the modifiers rendered.

        """
        region_idx = {rid: i for i, rid in enumerate(self.world.taz_zones_ids)}
        num_regions = len(self.world.taz_zones_ids)
        
        for mode in self.world.transport_modes:
            edges = self.world.model_transp.transport_network[str(mode)].es
            reg_ids = np.asarray(edges["region_id"])           
            reg_ids_compact = np.vectorize(region_idx.get)(reg_ids)
            zone_modifier = np.zeros((num_regions, len(self.world.action_set.types)-1))

            for col, act_id in enumerate(self.world.action_set.types[1:], start=0):
                vals  = np.asarray(edges[f"water_depth_modifier_action_{act_id}"])
                zone_modifier[:, col] = np.bincount(reg_ids_compact,
                                                                weights=vals,
                                                                minlength=num_regions)
            summed_modifiers = zone_modifier.sum(axis=1)
            #    Store it as a new column in the GeoDataFrame
            self.world.taz[f"{mode}_modifier"] = summed_modifiers*-1

            # 5) Now—just like render_transport_no_travel—call a Choropleth on that column:
            folium.Choropleth(
                geo_data=self.world.taz.set_index("zoneid"),
                data=self.world.taz,
                columns=["zoneid", f"{mode}_modifier"],
                key_on="feature.id",
                fill_color="YlOrRd",
                fill_opacity=0.5,
                line_opacity=0.2,
                highlight=True,
                legend_name=f"{mode} Modifier",
                name=f"Modifier_{mode}",
                show=False,
            ).add_to(map_render)

        return map_render
   
    def render_event(
            self: object,
            map_render: folium.Map):
        """
        Plot event data on the map.

        .. attention::
            This function is in development and may not work as expected.

        Args:
            map_render (folium.Map): The folium map to render the event data on.

        Returns:
            folium.Map: The updated folium map with the event data rendered.
        """

        # center = [event_gpd.geometry.y.mean(), event_gpd.geometry.x.mean()]
        # m = folium.Map(location=center, zoom_start=12)

        # # Normalize intensity for opacity scaling
        # max_intensity = event_gpd['intensity'].max()
        # for _, row in event_gpd.iterrows():
        #     folium.CircleMarker(
        #         location=[row.geometry.y, row.geometry.x],
        #         radius=2,
        #         color=None,
        #         fill=True,
        #         fill_color='blue',
        #         fill_opacity=min(row['intensity'] / max_intensity, 1.0)
        #     ).add_to(m)

        # m
        # Create GeoDataFrame from event data so it's easier to plot
        event = self.world.event
        event._set_coords_centroids()
        row_indices, col_indices = event.intensity.nonzero()
        lat = event.centroids.lat[col_indices]
        lon = event.centroids.lon[col_indices]
        int = event.intensity.data

        event_gdf = gpd.GeoDataFrame(
            {'intensity': int},
            geometry=gpd.points_from_xy(lon, lat),
            crs=CRS_25832
        ).to_crs(CRS_4326)

        # Clean some of the event_gdf so it is easier to plot
        # TODO


        # Create layer
        event_layer = folium.FeatureGroup(name="Events", 
                                           legend_name="Events",
                                           show=False)
        
        # Normalize intensity for opacity scaling
        max_intensity = event_gdf['intensity'].max()
        for _, row in event_gdf.iterrows():
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=2,
                color=None,
                fill=True,
                fill_color='blue',
                fill_opacity=min(row['intensity'] / max_intensity, 1.0)
            ).add_to(event_layer)

        # Add layer to the map
        event_layer.add_to(map_render);

        return map_render

    def render_human(
            self: object):
        """
        Renders the current environment state as an image/map, suitable for human viewing.
        """

        # from EPSG:4326 (WGS84) to EPSG:3857 (Web Mercator)
        transformer = Transformer.from_crs(CRS_25832, CRS_4326, always_xy=True)
        point = Point(self.world.taz.geometry.unary_union.centroid)
        center_map = transform(transformer.transform, point)
        map_render = folium.Map(location=[center_map.y, center_map.x], zoom_start=14)

        # Add layers of actions
        self.render_action_direct_cost(map_render)
        self.render_action_maintenance_cost(map_render)

        # Add layers of transport networks
        self.render_transport_networks(map_render)

        # Add layers of trips impacts
        if self.world.transport_include_routing:
            self.render_transport_direct_infrastructure(map_render)
            self.render_transport_travel_delays(map_render)
            self.render_transport_no_travel(map_render)
        
        # Add layers of wellbeing, quality of life, and aceessibility
        if self.world.WellbeingQualityOfLifeIsReward:
            self.render_quality_of_life_index(map_render)
       
        if self.world.WellbeingFGTCumulativeIsReward:
            self.render_fgt_cumulative_taz(map_render)
        
        if self.world.WellbeingFGTGravityIsReward:
            self.render_fgt_gravity_taz(map_render)

        if self.world.WellbeingQualityOfLifeIsReward or self.world.WellbeingFGTCumulativeIsReward or self.world.WellbeingFGTGravityIsReward:
            self.render_taz_pop(map_render)
        
        # Add GNN structure
        self.render_gnn_structure(map_render)

        # Add modifiers
        self.render_modifiers(map_render)

        # Add base layers and controls
        folium.TileLayer('cartodbpositron').add_to(map_render)
        folium.LayerControl(collapsed=False).add_to(map_render)

        # Display the map
        return map_render

